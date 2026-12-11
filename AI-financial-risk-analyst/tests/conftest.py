"""Shared real inputs, synthetic joined inputs and an independent source-data oracle."""

import csv
from fractions import Fraction

import pytest

from app.config import PROJECT_ROOT, Settings
from app.data_processing.loader import load_financial_data
from app.data_processing.preprocessor import preprocess_financial_data
from app.schemas import Customer, FXRate, Transaction


def read_source(name):
    with (PROJECT_ROOT / "data" / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="session")
def analysis_data():
    return preprocess_financial_data(load_financial_data())


@pytest.fixture(scope="session")
def source_oracle():
    customers = {row["customer_id"]: row for row in read_source("customers.csv")}
    rates = read_source("fx_rates.csv")
    result = []
    for row in read_source("transactions.csv"):
        eligible = [rate for rate in rates if rate["currency"] == row["currency"]
                    and rate["effective_from"] <= row["timestamp"][:10] <= rate["effective_to"]]
        assert len(eligible) == 1
        amount = Fraction(row["amount"]) * Fraction(eligible[0]["eur_per_unit"]) * 100
        cents = (2 * amount.numerator + amount.denominator) // (2 * amount.denominator)
        result.append({**row, **customers[row["customer_id"]], "cents": cents})
    return result


@pytest.fixture
def synthetic_data(tmp_path):
    tx = next(row for row in read_source("transactions.csv") if row["transaction_id"] == "T00601")
    customer = read_source("customers.csv")[0]
    fx = read_source("fx_rates.csv")[0]
    counter = 0

    def build(transactions=None, customers=None, rates=None):
        nonlocal counter
        counter += 1
        directory = tmp_path / str(counter)
        directory.mkdir()
        tables = [
            ("transactions", Transaction, [{**tx, **row} for row in (transactions if transactions is not None else [{}])]),
            ("customers", Customer, [{**customer, **row} for row in (customers if customers is not None else [{}])]),
            ("fx_rates", FXRate, [{**fx, **row} for row in (rates if rates is not None else [{}])]),
        ]
        for name, schema, rows in tables:
            with (directory / f"{name}.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(schema.model_fields))
                writer.writeheader()
                writer.writerows(rows)
        return preprocess_financial_data(load_financial_data(Settings(data_dir=directory)))

    return build
