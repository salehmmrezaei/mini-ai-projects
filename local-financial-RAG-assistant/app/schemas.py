from pydantic import BaseModel, Field, ConfigDict


class BaseSchema(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )


class PageSchema(BaseSchema):
    model_config = ConfigDict(str_strip_whitespace=False)

    page_number: int = Field(ge=1)
    text: str


class DocumentSchema(BaseSchema):
    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    total_pages: int = Field(ge=0)
    pages: list[PageSchema]
    metadata: dict = Field(default_factory=dict)


class ChunkSchema(BaseSchema):
    model_config = ConfigDict(str_strip_whitespace=False)
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    token_count: int = Field(gt=0)
    metadata: dict = Field(default_factory=dict)