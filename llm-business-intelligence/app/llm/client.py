from ollama import ChatResponse, Client
from config import MODEL_NAME, HOST, TEMPERATURE, TIME_OUT
from pydantic import BaseModel


class LLMClient:
    def __init__(self,
                 model: str=MODEL_NAME,
                 host: str=HOST,
                 temperature: float=TEMPERATURE,
                 timeout: float=TIME_OUT):
        self.model_name = model
        self.temperature = temperature
        self.client = Client(
            host=host,
            timeout=timeout
        )
    
    def communicate(self, prompt: str, system_prompt: str, schema: type[BaseModel]) -> BaseModel:
        response: ChatResponse = self.client.chat(
            model = self.model_name,
            messages=[
                {
                    'role': 'system',
                    'content': system_prompt
                },
                {
                    'role': 'user',
                    'content': prompt
                }
            ],
            format=schema.model_json_schema(),
            options={'temperature': self.temperature},
            think=False,
        )
        return schema.model_validate_json(response.message.content)
