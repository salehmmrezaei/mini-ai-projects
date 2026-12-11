"""Read the selected CSVs as strings without repairing or losing source records."""

from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from app.config import Settings
from app.schemas import Customer, FXRate, Transaction

logger = logging.getLogger(__name__)
TableKind = Literal["transactions", "customers", "fx_rates"]
ROW_SCHEMAS: dict[TableKind, type[BaseModel]] = {
    "transactions": Transaction, "customers": Customer, "fx_rates": FXRate,
}
SOURCE_ROW = "_source_row"


class DataLoadError(ValueError):
    """A file-level failure; the error never contains the contents of a source row."""

    def __init__(self, code: str, source: Path, message: str, row_number: int | None = None) -> None:
        self.code = code
        self.source = source
        self.row_number = row_number
        super().__init__(message)


@dataclass(frozen=True)
class LoadedTable:
    kind: TableKind
    source: Path
    frame: pd.DataFrame  # String values; index is the physical starting CSV line.


@dataclass(frozen=True)
class RawFinancialData:
    transactions: LoadedTable
    customers: LoadedTable
    fx_rates: LoadedTable


def _inspect_csv(text: str, source: Path, expected: list[str]) -> list[int]:
    """Pandas can tolerate short/long records; check syntax and width explicitly first."""
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        header = next(reader, None)
        if header is None:
            raise DataLoadError("empty_file", source, "CSV has no header")
        if len(set(header)) != len(header):
            raise DataLoadError("duplicate_columns", source, "CSV header contains duplicate columns", 1)
        if set(header) != set(expected):
            raise DataLoadError("invalid_columns", source, "CSV columns do not match the required schema", 1)
        row_numbers = []
        while True:
            start = reader.line_num + 1
            row = next(reader, None)
            if row is None:
                break
            if len(row) != len(header):
                raise DataLoadError("invalid_row_width", source, "CSV record has the wrong number of fields", start)
            row_numbers.append(start)
    except csv.Error as exc:
        raise DataLoadError("invalid_csv", source, "CSV quoting or syntax is invalid", reader.line_num) from exc
    return row_numbers


def load_csv(path: str | Path, kind: TableKind) -> LoadedTable:
    if kind not in ROW_SCHEMAS:
        raise ValueError("Unsupported financial table kind")
    source = Path(path).expanduser().resolve()
    try:
        with source.open(encoding="utf-8-sig", newline="") as handle:
            text = handle.read()
    except (OSError, UnicodeError) as exc:
        raise DataLoadError("unreadable_file", source, "Cannot read CSV as UTF-8") from exc
    columns = list(ROW_SCHEMAS[kind].model_fields)
    row_numbers = _inspect_csv(text, source, columns)
    try:
        frame = pd.read_csv(
            io.StringIO(text, newline=""), dtype=str, keep_default_na=False, na_filter=False,
            skip_blank_lines=False, on_bad_lines="error", index_col=False,
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise DataLoadError("invalid_csv", source, "Pandas could not parse the CSV") from exc
    if len(frame) != len(row_numbers):
        raise DataLoadError("row_count_mismatch", source, "CSV parsing changed the source record count")
    frame = frame.loc[:, columns].copy()
    frame.index = pd.Index(row_numbers, name=SOURCE_ROW, dtype="int64")
    logger.info("csv_loaded", extra={"event": "csv_loaded", "table": kind, "rows": len(frame)})
    return LoadedTable(kind, source, frame)


def load_financial_data(
    settings: Settings | None = None, *, transactions_path: str | Path | None = None,
    customers_path: str | Path | None = None, fx_rates_path: str | Path | None = None,
) -> RawFinancialData:
    """Explicit fixture overrides never concatenate dirty rows with production records."""
    settings = settings if settings is not None else Settings.from_env()
    return RawFinancialData(
        transactions=load_csv(transactions_path if transactions_path is not None else settings.transactions_path, "transactions"),
        customers=load_csv(customers_path if customers_path is not None else settings.customers_path, "customers"),
        fx_rates=load_csv(fx_rates_path if fx_rates_path is not None else settings.fx_rates_path, "fx_rates"),
    )
