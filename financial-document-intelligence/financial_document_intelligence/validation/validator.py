"""Deterministic checks on consolidated, evidence-checked financial data.

Default policies: net invoice line totals, signed discounts, two-decimal
currency rounding and simple gross-minus-deductions payslips. Adjust the
policy for documents with other accounting conventions.
"""
from decimal import Decimal, ROUND_HALF_UP
from typing import Literal

from pydantic import BaseModel, Field
from financial_document_intelligence.schemas import InvoiceData, PayslipData, FinancialReportData


class ValidationCheck(BaseModel):
    rule: str
    status: Literal['passed', 'failed', 'skipped']
    message: str
    expected: str | None = None
    actual: str | None = None


class ValidationReport(BaseModel):
    status: Literal['complete', 'incomplete', 'inconsistent', 'review_required', 'failed']
    checks: list[ValidationCheck] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    review_reasons: list[str] = Field(default_factory=list)


class FinancialValidator:
    def __init__(self, tolerance: Decimal = Decimal('0.01'),
                 rounding_unit: Decimal = Decimal('0.01'),
                 blank_discount_is_zero: bool = False,
                 net_line_totals: bool = True,
                 simple_payroll: bool = True):
        if not tolerance.is_finite() or tolerance < 0:
            raise ValueError('Tolerance must be finite and nonnegative.')
        if not rounding_unit.is_finite() or rounding_unit <= 0 or rounding_unit.normalize().as_tuple().digits != (1,):
            raise ValueError('Rounding unit must be a positive power of ten.')
        self.tolerance = tolerance
        self.rounding_unit = rounding_unit
        self.blank_discount_is_zero = blank_discount_is_zero
        self.net_line_totals = net_line_totals
        self.simple_payroll = simple_payroll

    @staticmethod
    def value(obj, name):
        field = getattr(obj, name, None)
        return field.value if field is not None else None

    @staticmethod
    def sum_known(values):
        values = list(values)
        return sum(values, Decimal('0')) if values and all(v is not None for v in values) else None

    def compare(self, report, rule, expected, actual, *, exact=False):
        if expected is None or actual is None:
            report.checks.append(ValidationCheck(rule=rule, status='skipped',
                message='Required operands unavailable; no consistency conclusion.'))
            return
        passed = abs(expected - actual) <= (Decimal('0') if exact else self.tolerance)
        report.checks.append(ValidationCheck(rule=rule, status='passed' if passed else 'failed',
            message='Values reconcile.' if passed else 'Values do not reconcile under configured accounting assumptions.',
            expected=str(expected), actual=str(actual)))

    @staticmethod
    def ordered(report, rule, start, end):
        if start is None or end is None:
            report.checks.append(ValidationCheck(rule=rule, status='skipped', message='Date unavailable.'))
        else:
            passed = start <= end
            report.checks.append(ValidationCheck(rule=rule, status='passed' if passed else 'failed',
                message='Dates are ordered.' if passed else 'End date precedes start date.',
                expected=f'on or after {start}', actual=str(end)))

    def require(self, report, obj, names, prefix=''):
        for name in names:
            if self.value(obj, name) is None:
                report.missing_fields.append(prefix + name)

    def validate_invoice(self, data, report):
        v = lambda name: self.value(data, name)
        self.require(report, data, ('invoice_number', 'invoice_date', 'due_date', 'supplier',
                                    'customer', 'currency', 'subtotal', 'tax_amount', 'total_amount'))
        self.ordered(report, 'invoice_dates', v('invoice_date'), v('due_date'))
        before, discount, subtotal = v('subtotal_before_discounts'), v('total_discount'), v('subtotal')
        tax, total, paid, due = (v(k) for k in ('tax_amount', 'total_amount', 'amount_paid', 'amount_due'))
        self.compare(report, 'subtotal_after_discount', before + discount if before is not None and discount is not None else None, subtotal)
        self.compare(report, 'grand_total', subtotal + tax if subtotal is not None and tax is not None else None, total)
        self.compare(report, 'outstanding_balance', total - paid if total is not None and paid is not None else None, due)
        if (paid is None) != (due is None):
            report.review_reasons.append('Settlement details are partial; outstanding balance cannot be reconciled.')
        if not data.line_items:
            report.missing_fields.append('line_items')
        if self.net_line_totals:
            self.compare(report, 'line_amount_sum', self.sum_known(self.value(i, 'amount') for i in data.line_items), subtotal)
        else:
            report.review_reasons.append('Line-total accounting convention not established.')
        gross_values, discount_values = [], []
        for index, item in enumerate(data.line_items):
            path = f'line_items[{index}]'
            self.require(report, item, ('description', 'quantity', 'unit_price', 'amount'), path + '.')
            qty, price, d, amount = (self.value(item, k) for k in ('quantity', 'unit_price', 'discount', 'amount'))
            gross = qty * price if qty is not None and price is not None else None
            gross_values.append(gross)
            if d is None and self.blank_discount_is_zero:
                d = Decimal('0')
            discount_values.append(d)
            if self.net_line_totals:
                self.compare(report, path + '.arithmetic', gross + d if gross is not None and d is not None else None, amount)
                if d is None:
                    report.review_reasons.append(path + ': discount not specified; line arithmetic not fully checked.')
        if before is not None and self.net_line_totals:
            self.compare(report, 'gross_line_sum', self.sum_known(gross_values), before)
        if discount is not None and self.net_line_totals:
            self.compare(report, 'line_discount_sum', self.sum_known(discount_values), discount)
        codes = [self.value(i, 'item_code') for i in data.line_items]
        normalized = [c.strip().casefold() for c in codes if c and c.strip()]
        if len(set(normalized)) != len(normalized):
            report.review_reasons.append('Repeated item codes; confirm whether rows are duplicates.')
        if data.tax_breakdown:
            for index, row in enumerate(data.tax_breakdown):
                path = f'tax_breakdown[{index}]'
                self.require(report, row, ('tax_rate', 'taxable_amount', 'tax_amount', 'total_amount'), path + '.')
                rate, base, vat, inclusive = (self.value(row, k) for k in ('tax_rate', 'taxable_amount', 'tax_amount', 'total_amount'))
                expected = (base * rate / Decimal('100')).quantize(self.rounding_unit, rounding=ROUND_HALF_UP) if base is not None and rate is not None else None
                self.compare(report, path + '.vat', expected, vat)
                self.compare(report, path + '.inclusive_total', base + vat if base is not None and vat is not None else None, inclusive)
            for field, expected, rule in [('taxable_amount', subtotal, 'vat_base_sum'), ('tax_amount', tax, 'vat_amount_sum'), ('total_amount', total, 'vat_inclusive_sum')]:
                self.compare(report, rule, self.sum_known(self.value(row, field) for row in data.tax_breakdown), expected)
            rates = [self.value(row, 'tax_rate') for row in data.tax_breakdown]
            if len(set(rates)) != len(rates):
                report.review_reasons.append('Repeated VAT rates; confirm distinct tax categories versus duplicated rows.')
            if self.net_line_totals and len(set(rates)) == len(rates) and data.line_items and all(self.value(i, 'tax_rate') is not None and self.value(i, 'amount') is not None for i in data.line_items):
                for rate in sorted(set(rates) | {self.value(i, 'tax_rate') for i in data.line_items}):
                    row = next((r for r in data.tax_breakdown if self.value(r, 'tax_rate') == rate), None)
                    line_base = sum((self.value(i, 'amount') for i in data.line_items if self.value(i, 'tax_rate') == rate), Decimal('0'))
                    self.compare(report, f'vat_rate_{rate}_line_base', line_base, self.value(row, 'taxable_amount') if row else None)
                    if row is None:
                        report.review_reasons.append(f'Line VAT rate {rate} has no aggregate breakdown row.')
        elif v('tax_rate') is not None:
            expected = (subtotal * v('tax_rate') / Decimal('100')).quantize(self.rounding_unit, rounding=ROUND_HALF_UP) if subtotal is not None else None
            self.compare(report, 'single_rate_vat', expected, tax)
        elif tax is not None and tax != 0:
            report.review_reasons.append('VAT amount present without rate or breakdown; calculation not independently checked.')

    def validate_payslip(self, data, report):
        self.require(report, data, ('employee_name', 'employer_name', 'salary_period', 'currency', 'gross_salary', 'total_deductions', 'net_salary'))
        gross, deductions, net = (self.value(data, k) for k in ('gross_salary', 'total_deductions', 'net_salary'))
        if self.simple_payroll:
            self.compare(report, 'net_salary', gross - deductions if gross is not None and deductions is not None else None, net)
        else:
            report.review_reasons.append('Payroll additions or reimbursements may require a different net salary formula.')
        if data.deductions:
            self.compare(report, 'deduction_sum', self.sum_known(self.value(i, 'amount') for i in data.deductions), deductions)
        self.ordered(report, 'salary_period_dates', self.value(data, 'period_start'), self.value(data, 'period_end'))

    def validate_report(self, data, report):
        self.require(report, data, ('organization', 'reporting_period'))
        if not data.metrics:
            report.missing_fields.append('metrics')
        for index, metric in enumerate(data.metrics):
            self.require(report, metric, ('name', 'value', 'unit', 'reporting_period'), f'metrics[{index}].')
        self.ordered(report, 'reporting_period_dates', self.value(data, 'period_start'), self.value(data, 'period_end'))
        report.review_reasons.append('Financial report metrics require domain-specific reconciliation; no general accounting identity inferred.')

    def validate(self, data, *, pages=(), failed_pages=(), merge_issues=(), hybrid_issues=(), page_results=()):
        report = ValidationReport(status='complete')
        if data is None or not data.model_dump(exclude_none=True, exclude_defaults=True):
            report.status = 'failed'
            report.review_reasons.append('No consolidated financial data available.')
            return report
        if isinstance(data, InvoiceData):
            self.validate_invoice(data, report)
        elif isinstance(data, PayslipData):
            self.validate_payslip(data, report)
        elif isinstance(data, FinancialReportData):
            self.validate_report(data, report)
        else:
            raise TypeError('Unsupported financial data schema.')
        if failed_pages:
            report.review_reasons.append(f'Failed page processing: {sorted(set(failed_pages))}.')
        if merge_issues:
            report.review_reasons.append('Unresolved document merge issues; inspect diagnostics.')
        if any(i.get('code') in {'scalar_conflict', 'rule_error'} for i in hybrid_issues):
            report.review_reasons.append('Unresolved hybrid conflicts or rule extraction errors.')
        ocr_pages = {p['page_number'] for p in pages if p.get('extraction_method') in {'ocr', 'mixed'} or p.get('ocr_text') or p.get('ocr_confidence') is not None}
        ocr_pages.update(i['extraction_page'] for i in hybrid_issues if i.get('code') == 'ocr_rows_selected' and 'extraction_page' in i)
        if ocr_pages:
            report.review_reasons.append(f'OCR content on pages {sorted(ocr_pages)} requires source review; arithmetic cannot certify OCR accuracy.')
        for p in pages:
            if p.get('warning') and p.get('extraction_method') != 'none':
                report.review_reasons.append(f"Page {p['page_number']}: {p['warning']}")
        for p in page_results:
            if p.status == 'skipped':
                source = next((x for x in pages if x['page_number'] == p.page_number), {})
                if source.get('extraction_method') in {'ocr', 'mixed'}:
                    report.review_reasons.append(f'Page {p.page_number}: OCR page skipped without usable content.')
        if any(c.status == 'failed' for c in report.checks):
            report.status = 'inconsistent'
        elif report.missing_fields or failed_pages:
            report.status = 'incomplete'
        elif report.review_reasons or not any(c.status == 'passed' for c in report.checks):
            report.status = 'review_required'
        return report
