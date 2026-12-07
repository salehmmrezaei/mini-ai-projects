from app.schemas import (
    TaskType,
    ClassificationSchema,
    ExtractionSchema,
    SummarizationSchema,
    QuestionAnswerSchema,
    ReasoningSchema
)

from app.llm.prompts import (
    CLASSIFICATION_PROMPT,
    EXTRACTION_PROMPT,
    SUMMARIZATION_PROMPT,
    QA_PROMPT,
    REASONING_PROMPT
)


class TaskRegistry:
    def __init__(self):
        self.registry = {
            TaskType.CLASSIFICATION: {
                "output_schema": ClassificationSchema,
                "system_prompt": CLASSIFICATION_PROMPT
            },
            TaskType.EXTRACTION: {
                "output_schema": ExtractionSchema,
                "system_prompt": EXTRACTION_PROMPT
            },
            TaskType.SUMMARIZATION: {
                "output_schema": SummarizationSchema,
                "system_prompt": SUMMARIZATION_PROMPT
            },
            TaskType.QA: {
                "output_schema": QuestionAnswerSchema,
                "system_prompt": QA_PROMPT
            },
            TaskType.REASONING: {
                "output_schema": ReasoningSchema,
                "system_prompt": REASONING_PROMPT
            }
        }

    def get(self, task: TaskType):
        return self.registry[task]