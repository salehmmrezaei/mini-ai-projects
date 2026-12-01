from pydantic import BaseModel, Field
from decimal import Decimal
from typing import Literal

class CustomerLoanRequest(BaseModel):
    name: str | None
    occupation: str | None
    monthly_income: Decimal | None = Field(gt=0)
    income_basis: Literal["net", "gross"] | None
    requested_loan: Decimal | None = Field(gt=0)
    currency: Literal["EUR", "USD"] | None

    