from enum import Enum
from typing import Annotated, Literal
from pydantic import BaseModel, Field, ConfigDict, model_validator


NonEmptyString = Annotated[str, Field(min_length=1)]


class TaskType(str, Enum):
    CLASSIFICATION = "classification"
    EXTRACTION = "extraction"
    SUMMARIZATION = "summarization"
    QA = "qa"
    REASONING = "reasoning"


class BaseSchema(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )


class InputSchema(BaseSchema):
    document_text: NonEmptyString
    user_request: NonEmptyString
    source_file: str | None = None


class TaskInstruction(BaseSchema):
    task: TaskType
    instruction: NonEmptyString

class TaskRouterSchema(BaseSchema):
    """
    TaskRouterSchema defines what the LLM must return after analyzing the user's request.
    validate_routing() ensures the routing response is logically valid:
        - If clarification is required, there must be a question and no tasks.
        - Otherwise, there must be at least one task and no clarification question.
    Example:
        User: "Do something with this document."
        LLM returns:
            {
                "tasks": [],
                "reason": "The requested operation is unclear.",
                "clarification_required": true,
                "clarification_question": "What would you like me to do?"
            }
    """
    tasks: list[TaskInstruction]
    reason: NonEmptyString
    clarification_required: bool = False
    clarification_question: NonEmptyString | None = None

    @model_validator(mode="after")
    def validate_routing(self):
        if self.clarification_required:
            if not self.clarification_question:
                raise ValueError("Clarification question is required.")

            if self.tasks:
                raise ValueError("Tasks must be empty during clarification.")

        else:
            if not self.tasks:
                raise ValueError("At least one task is required.")

            if self.clarification_question is not None:
                raise ValueError("Unexpected clarification question.")

        return self


class Evidence(BaseSchema):
    quote: NonEmptyString


class ExtractedField(BaseSchema):
    name: NonEmptyString
    value: str | int | float | bool | None
    evidence: Evidence | None = None


class ClassificationSchema(BaseSchema):
    document_type: Literal["email", "invoice", "unknown"]
    language: Literal["it", "en", "mixed", "unknown"]


class ExtractionSchema(BaseSchema):
    fields: list[ExtractedField]
    missing_fields: list[str]


class SummarizationSchema(BaseSchema):
    summary: NonEmptyString
    key_points: list[str]


class QuestionAnswerSchema(BaseSchema):
    question: NonEmptyString
    answer: str | None
    evidence: list[Evidence]


class ReasoningSchema(BaseSchema):
    analysis: NonEmptyString
    conclusion: str | None
    evidence: list[Evidence]
    missing_information: list[str]


class TaskResult(BaseSchema):
    task: TaskType
    instruction: NonEmptyString
    result: (
        ClassificationSchema
        | ExtractionSchema
        | SummarizationSchema
        | QuestionAnswerSchema
        | ReasoningSchema
    )


class FinalOutputSchema(BaseSchema):
    source_file: str | None
    user_request: NonEmptyString
    routing: TaskRouterSchema
    results: list[TaskResult]
    status: Literal["completed", "clarification_required"]