from enum import Enum
from typing import Annotated, Literal
from pydantic import BaseModel, Field, ConfigDict, model_validator


NonEmptyString = Annotated[str, Field(min_length=1)]

class BaseSchema(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

class InputSchema(BaseSchema):
    document_text: NonEmptyString
    source_file: str | None = None