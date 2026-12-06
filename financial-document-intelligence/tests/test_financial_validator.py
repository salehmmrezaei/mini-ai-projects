from decimal import Decimal

import pytest
from financial_document_intelligence.schemas import InvoiceData, PayslipData, FinancialReportData
from financial_document_intelligence.validation.validator import FinancialValidator


def field(value, page=1):
    return {'value': value, 'evidence': {'page_number': page, 'source': 'text', 'quote': str(value)}}


def invoice(**overrides):
    # Synthetic data; evidence validation is tested separately.
    data = {k: field(v) for k, v in {
        'invoice_number': 'INV-001', 'invoice_date': '2026-01-01',
        'due_date': '2026-01-31', 'supplier': 'Supplier Ltd',
        'customer': 'Customer Ltd', 'currency': 'EUR',
        'subtotal_before_discounts': '100', 'total_discount': '-10',
        'subtotal': '90', 'tax_amount': '18', 'total_amount': '108',
        'amount_paid': '20', 'amount_due': '88',
    }.items()}
    data['line_items'] = [{k: field(v) for k, v in {
        'item_code': 'A01', 'description': 'Item', 'quantity': '2',
        'unit_price': '50', 'discount': '-10', 'tax_rate': '20', 'amount': '90',
    }.items()}]
    data['tax_breakdown'] = [{k: field(v) for k, v in {
        'tax_rate': '20', 'taxable_amount': '90', 'tax_amount': '18', 'total_amount': '108',
    }.items()}]
    data.update(overrides)
    return InvoiceData.model_validate(data)


def checks(report):
    return {c.rule: c.status for c in report.checks}


def test_consistent_invoice():
    data = invoice()
    before = data.model_dump_json()
    result = FinancialValidator().validate(data)
    assert result.status == 'complete'
    assert all(c.status == 'passed' for c in result.checks)
    assert data.model_dump_json() == before


def test_inconsistent_grand_total():
    result = FinancialValidator().validate(invoice(total_amount=field('999')))
    assert result.status == 'inconsistent'
    assert checks(result)['grand_total'] == 'failed'


def test_missing_required_date():
    result = FinancialValidator().validate(invoice(due_date=None))
    assert result.status == 'incomplete'
    assert 'due_date' in result.missing_fields
    assert checks(result)['invoice_dates'] == 'skipped'


def test_date_order():
    result = FinancialValidator().validate(invoice(due_date=field('2025-12-31')))
    assert checks(result)['invoice_dates'] == 'failed'


def test_partial_payment():
    result = FinancialValidator().validate(invoice(amount_due=field('90')))
    assert checks(result)['outstanding_balance'] == 'failed'


def test_missing_amount_does_not_sum_as_zero():
    data = invoice()
    data.line_items[0].amount = None
    result = FinancialValidator().validate(data)
    assert checks(result)['line_amount_sum'] == 'skipped'
    assert 'line_items[0].amount' in result.missing_fields


def test_blank_discount_is_not_zero_by_default():
    data = invoice()
    data.line_items[0].discount = None
    result = FinancialValidator().validate(data)
    assert checks(result)['line_items[0].arithmetic'] == 'skipped'
    assert result.status == 'review_required'
    assert checks(FinancialValidator(blank_discount_is_zero=True).validate(data))['line_items[0].arithmetic'] == 'failed'


def test_ocr_requires_review_even_if_totals_pass():
    result = FinancialValidator().validate(invoice(), pages=[{'page_number': 1, 'extraction_method': 'ocr'}])
    assert result.status == 'review_required'
    assert checks(result)['grand_total'] == 'passed'


def test_merge_conflict_requires_review():
    result = FinancialValidator().validate(invoice(), merge_issues=[{'code': 'scalar_conflict'}])
    assert result.status == 'review_required'


def test_failed_page_marks_incomplete():
    result = FinancialValidator().validate(invoice(), failed_pages=[2])
    assert result.status == 'incomplete'


def test_wrong_tax_rate_calculation():
    data = invoice()
    data.tax_breakdown[0].tax_rate = type(data.tax_breakdown[0].tax_rate).model_validate(field('22'))
    assert checks(FinancialValidator().validate(data))['tax_breakdown[0].vat'] == 'failed'


def test_empty_document_fails():
    assert FinancialValidator().validate(None).status == 'failed'
    assert FinancialValidator().validate(InvoiceData()).status == 'failed'


def test_decimal_tolerance():
    data = invoice(total_amount=field('108.01'))
    assert checks(FinancialValidator().validate(data))['grand_total'] == 'passed'
    assert checks(FinancialValidator(tolerance=Decimal('0')).validate(data))['grand_total'] == 'failed'


def test_payslip():
    data = PayslipData.model_validate({k: field(v) for k, v in {
        'employee_name': 'Employee', 'employer_name': 'Employer', 'salary_period': 'January 2026',
        'currency': 'EUR', 'gross_salary': '1000', 'total_deductions': '200', 'net_salary': '800',
    }.items()})
    assert checks(FinancialValidator().validate(data))['net_salary'] == 'passed'
    data.net_salary = type(data.net_salary).model_validate(field('900'))
    assert FinancialValidator().validate(data).status == 'inconsistent'


def test_report_requires_domain_review():
    data = FinancialReportData.model_validate({'organization': field('Company'), 'reporting_period': field('2026'),
        'metrics': [{'name': field('Revenue'), 'value': field('1000'), 'unit': field('EUR'), 'reporting_period': field('2026')}]})
    assert FinancialValidator().validate(data).status == 'review_required'
