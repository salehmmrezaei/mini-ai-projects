"""Independent CSV/Decimal reference implementation, used only for assessment."""
import csv
import re
import subprocess
import tempfile
from collections import defaultdict, Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import pymupdf


def load_source(settings):
    def read(path):
        with path.open() as f: return list(csv.DictReader(f))
    customers={r['customer_id']:r for r in read(settings.customers_path)}
    rates=read(settings.fx_rates_path)
    rows=read(settings.transactions_path)
    assert len({r['transaction_id'] for r in rows})==len(rows)
    for r in rows:
        customer=customers[r['customer_id']]
        assert customer['account_id']==r['account_id']
        r.update(customer)
        r['local_date']=r['timestamp'][:10]
        applicable=[x for x in rates if x['currency']==r['currency'] and x['effective_from']<=r['local_date']<=x['effective_to']]
        assert len(applicable)==1
        r['amount']=Decimal(r['amount'])
        r['eur_per_unit']=Decimal(applicable[0]['eur_per_unit'])
        r['amount_eur']=(r['amount']*r['eur_per_unit']).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
    return rows


def reference_risk(rows):
    matches=defaultdict(set);deposits=defaultdict(list)
    for r in rows:
        if r['status']!='COMPLETED': continue
        tx=r['transaction_id'];amount=r['amount_eur']
        if amount>=Decimal('10000'): matches[tx].add('R01')
        if r['direction']=='OUT':
            if r['risk_level']=='HIGH' and amount>=Decimal('5000'): matches[tx].add('R02')
            if r['channel']=='WIRE' and r['counterparty_country'] in {'BR','SG'} and amount>=Decimal('3000'): matches[tx].add('R03')
            if r['kyc_status'] in {'PENDING','EXPIRED'}: matches[tx].add('R05')
            if r['account_status']=='RESTRICTED': matches[tx].add('R06')
        if r['direction']=='IN' and r['channel']=='CASH': deposits[r['customer_id'],r['local_date']].append(r)
    groups={}
    for group in deposits.values():
        if len(group)>=3 and sum(r['amount_eur'] for r in group)>=Decimal('10000'):
            for r in group:
                matches[r['transaction_id']].add('R04');groups[r['transaction_id']]=group
    return dict(matches),groups


def selected(rows,task,default_completed=True):
    filters=[f.model_dump() for f in task.filters]
    if default_completed and not any(f['column']=='status' for f in filters):
        filters.append({'column':'status','operator':'eq','value':'COMPLETED'})
    def match(row,f):
        value=row[f['column']]; values=f['value'] if isinstance(f['value'],list) else [f['value']]
        if isinstance(value,Decimal): values=list(map(Decimal,values))
        op=f['operator'];a=values[0]
        if op=='eq': return value==a
        if op=='ne': return value!=a
        if op=='in': return value in values
        if op=='not_in': return value not in values
        if op=='between': return a<=value<=values[1]
        if op=='gt': return value>a
        if op=='gte': return value>=a
        if op=='lt': return value<a
        return value<=a
    return [r for r in rows if all(match(r,f) for f in filters) and
            (not task.period or task.period.start.isoformat()<=r['local_date']<=task.period.end.isoformat())]


def financial_expected(rows,task):
    data=selected(rows,task)
    if task.operation=='list':
        data=sorted(data,key=lambda r:r['transaction_id'])
        for order in reversed(task.sort_by): data.sort(key=lambda r:r[order.column],reverse=order.direction=='desc')
        columns=task.columns or list(data[0]) if data else task.columns
        return [{k:r[k] for k in columns} for r in data]
    groups=defaultdict(list)
    if task.group_by:
        for r in data: groups[tuple(r[k] for k in task.group_by)].append(r)
    else: groups[()]=data
    output=[]
    for key,group in sorted(groups.items()):
        vals=[r[task.column] for r in group] if task.column else []
        if task.operation=='count': value=len(group)
        elif task.operation=='sum': value=sum(vals,Decimal('0.00'))
        elif task.operation=='mean': value=(sum(vals)/len(vals)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP) if vals else None
        elif task.operation=='min': value=min(vals) if vals else None
        else: value=max(vals) if vals else None
        output.append({**dict(zip(task.group_by,key)),'value':value})
    for order in reversed(task.sort_by): output.sort(key=lambda r:r[order.column],reverse=order.direction=='desc')
    return output


def pdf_pages(settings):
    """Independent whole-page Tesseract OCR, rather than the app's extraction pipeline."""
    doc=pymupdf.open(settings.policies_path);pages={}
    with tempfile.TemporaryDirectory() as folder:
        for index,page in enumerate(doc):
            text=page.get_text()
            if index>=2:
                path=Path(folder)/f'page{index+1}.png'
                page.get_pixmap(dpi=200).save(path)
                text=subprocess.run([settings.tesseract_executable,str(path),'stdout','-l','eng'],
                                    check=True,capture_output=True,text=True).stdout
            pages[index+1]=text
    return pages


def normalize(text): return re.sub(r'[^a-z0-9]','',text.lower())


def verify_response(response,plan,rows,pages):
    errors=[];risk,groups=reference_risk(rows)
    by_id={r['transaction_id']:r for r in rows}
    tasks={t.task_id:t for t in getattr(plan,'tasks',[])}
    for result in response.results:
        task=tasks[result.task_id]
        if result.kind=='financial':
            expected=financial_expected(rows,task)
            actual=result.model_dump(mode='json')['rows']
            def json_value(v): return str(v) if isinstance(v,Decimal) else v
            expected=[{k:json_value(v) for k,v in r.items()} for r in expected]
            # List outputs may select the app's approved column subset by default.
            if task.operation=='list': expected=[{k:r[k] for k in actual[0]} for r in expected] if actual else expected
            if actual!=expected[:task.limit] or result.total_rows!=len(expected): errors.append('financial rows/totals differ from independent CSV oracle')
        elif result.kind=='risk':
            expected={r['transaction_id']:risk[r['transaction_id']] for r in selected(rows,task)
                      if r['transaction_id'] in risk and (not task.rule_ids or set(task.rule_ids)&risk[r['transaction_id']])}
            if result.total_flagged!=len(expected): errors.append('risk total differs from independent oracle')
            if set(result.matched_rule_ids)!={x for ids in expected.values() for x in ids}: errors.append('risk rule summary incomplete')
            for finding in result.findings:
                if {m.rule_id for m in finding.matches}!=expected.get(finding.transaction_id): errors.append('risk matches differ')
                for match in finding.matches:
                    expected_locations={'R01':{(1,'2')},'R02':{(1,'2')},'R03':{(1,'2'),(2,'4')},
                                        'R04':{(2,'5')},'R05':{(3,'7')},'R06':{(3,'8')}}
                    if {(s.page,s.section) for s in match.sources}!=expected_locations[match.rule_id]: errors.append('rule/source association differs from PDF')
                    for key,value in match.facts.items():
                        if key in by_id[finding.transaction_id] and str(value)!=str(by_id[finding.transaction_id][key]):
                            errors.append('risk evidence fact differs from source CSV')
                    if match.rule_id=='R04':
                        group=groups[finding.transaction_id]
                        if set(match.transaction_ids)!={r['transaction_id'] for r in group}: errors.append('missing cash contributors')
                        if Decimal(str(match.facts['sum_amount_eur']))!=sum(r['amount_eur'] for r in group): errors.append('cash total differs')
                if finding.priority!=('HIGH' if len(finding.matches)>=2 else 'MEDIUM'): errors.append('priority differs')
    refs=[*response.citations]
    for result in response.results:
        refs.extend(getattr(result,'sources',[]))
        refs.extend(getattr(result,'policy_sources',[]))
        for f in getattr(result,'findings',[]):
            for m in f.matches: refs.extend(m.sources)
    for source in refs:
        page=pages[source.page]
        headings=list(re.finditer(r'^\s*(\d{1,2})\.\s',page,re.MULTILINE))
        section=''
        for index,heading in enumerate(headings):
            if heading.group(1)==source.section:
                section=page[heading.start():headings[index+1].start() if index+1<len(headings) else len(page)]
        if source.filename!='policies.pdf' or normalize(source.quote) not in normalize(section) or normalize(source.policy_id) not in normalize(page) or normalize(source.version) not in normalize(page):
            errors.append('citation quote not found in independent PDF extraction: '+source.source_id)
    return sorted(set(errors))
