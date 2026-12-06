from datetime import date
from decimal import Decimal

import pytest

from financial_document_intelligence.extraction.normalizer import Normalizer


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("05/11/2026", date(2026, 11, 5)),
        ("05/12/2026", date(2026, 12, 5)),
        ("2026-12-05", date(2026, 12, 5)),
        ("31/02/2026", None)
    ]
)
def test_normalize_date(raw, expected):
    normalizer = Normalizer(day_first=True)

    assert normalizer.normalize_date(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("€4.513,17", Decimal("4513.17")),
        ("€3.718,50", Decimal("3718.50")),
        ("$1,250.50", Decimal("1250.50")),
        ("-€73,40", Decimal("-73.40")),
        ("(€40,00)", Decimal("-40.00")),
        ("€0,00", Decimal("0.00")),
        ("invalid", None)
    ]
)
def test_normalize_amount(raw, expected):
    normalizer = Normalizer()

    assert normalizer.normalize_amount(raw) == expected


def test_date_from_evidence():
    normalizer = Normalizer(day_first=True)

    assert normalizer.normalize_date_from_evidence(
        "Due date: 05/12/2026"
    ) == date(2026, 12, 5)


def test_amount_from_evidence():
    normalizer = Normalizer()

    assert normalizer.normalize_amount_from_evidence(
        "Grand total (including VAT) €4.513,17"
    ) == Decimal("4513.17")


def test_ambiguous_evidence():
    normalizer = Normalizer()

    assert normalizer.normalize_amount_from_evidence(
        "Net €1000 VAT €220"
    ) is None


def test_ambiguous_currency():
    normalizer = Normalizer()

    assert normalizer.normalize_currency("$") is None
