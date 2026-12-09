from ollama import Client

from schemas import ContextSchema, LLMOutputSchema
from generation.prompts import SYSTEM_PROMPT

from config import (
    LLM_MODEL,
    LLM_HOST,
    LLM_TEMPERATURE,
    LLM_CONTEXT_WINDOW,
    TIME_OUT
)


class LLMClient:

    def __init__(self):
        self.client = Client(
            host=LLM_HOST,
            timeout=TIME_OUT
        )

    def generate(
        self,
        query: str,
        context: ContextSchema
    ) -> LLMOutputSchema:

        response = self.client.chat(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{query}\n\n"
                        f"Evidence:\n{context.context}"
                    )
                }
            ],
            format=LLMOutputSchema.model_json_schema(),
            options={
                "temperature": LLM_TEMPERATURE,
                "num_ctx": LLM_CONTEXT_WINDOW
            },
            stream=False
        )

        return LLMOutputSchema.model_validate_json(
            response.message.content
        )