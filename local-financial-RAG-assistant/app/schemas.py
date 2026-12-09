from pydantic import (BaseModel, Field, ConfigDict, model_validator)
from typing import Literal

class BaseSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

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
    
    @model_validator(mode="after")
    def validate_pages(self):
        if self.total_pages != len(self.pages):
            raise ValueError("Inconsistent page count.")
        for index, page in enumerate(self.pages, start=1):
            if page.page_number != index:
                raise ValueError("Inconsistent page numbering.")
        return self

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

class EmbeddedChunkSchema(BaseSchema):
    chunk: ChunkSchema
    embedding: list[float] = Field(min_length=1)
    embedding_model: str

class RetrievedChunkSchema(BaseSchema):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int = Field(ge=1)
    text: str
    distance: float
    similarity: float
    metadata: dict = Field(default_factory=dict)

class KeywordRetrievedChunkSchema(BaseSchema):
    chunk: ChunkSchema
    score: float

class HybridRetrievedChunkSchema(BaseSchema):
    chunk: ChunkSchema
    rrf_score: float = Field(ge=0)
    semantic_rank: int | None = Field(default=None, ge=1)
    keyword_rank: int | None = Field(default=None, ge=1)

class RerankedChunkSchema(BaseSchema):
    chunk: ChunkSchema
    rrf_score: float
    rerank_score: float
    semantic_rank: int | None = None
    keyword_rank: int | None = None

class SourceSchema(BaseSchema):
    model_config = ConfigDict(str_strip_whitespace=False)
    source_id: str
    chunk_id: str
    filename: str
    page_number: int = Field(ge=1)
    text: str

class ContextSchema(BaseSchema):
    context: str
    sources: list[SourceSchema]



AnswerStatus = Literal[
    "answered",
    "insufficient_evidence",
    "conflicting_evidence"
]

class ClaimSchema(BaseSchema):
    text: str = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)

class LLMOutputSchema(BaseSchema):
    status: AnswerStatus
    claims: list[ClaimSchema]

class RAGResponseSchema(BaseSchema):
    question: str
    answer: str
    status: AnswerStatus
    claims: list[ClaimSchema]
    sources: list[SourceSchema]