from ollama import chat
from ollama import ChatResponse
from ollama import Client
from financial_document_intelligence.config import *
import json


class LLMClient:
    def __init__(
        self,
        model: str = MODEL_NAME,
        host: str = HOST,
        temperature: float = TEMPERATURE,
        timeout: float = TIMEOUT
    ):
        self.model = model
        self.temperature = temperature

        self.client = Client(
            host=host,
            timeout=timeout
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        schema: dict | None = None
    ) -> str:
        messages = []

        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })

        messages.append({
            "role": "user",
            "content": prompt
        })

        response = self.client.chat(
            model=self.model,
            messages=messages,
            format=schema if schema is not None else "json",
            options={
                "temperature": self.temperature
            },
            stream=False,
            think=False
        )

        return response.message.content

    def generate_json(
        self,
        prompt: str,
        system_prompt: str = "",
        schema: dict | None = None
    ) -> dict:
        response = self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            schema=schema
        )

        result = json.loads(response)

        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")

        return result
