"""Local schema-constrained explanation planning; authoritative text is rendered later."""
import json
from app.config import Settings
from app.generation.llm_client import OllamaClient
from app.generation.context_builder import ExplanationContext

class ResponseGenerator:
    def __init__(self, settings: Settings | None = None, client: OllamaClient | None = None):
        self.settings = settings or Settings.from_env()
        self.client = client or OllamaClient(self.settings,role='generator')

    def measure(self, prompt: str, schema: dict) -> dict[str,int]:
        return self.client.measure_context(prompt,schema,enforce=False)

    def generate(self, context: ExplanationContext) -> dict:
        return json.loads(self.client.generate_json(context.prompt,context.schema,context.budget))
