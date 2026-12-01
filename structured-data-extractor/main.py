from ollama import Client
from pydantic import BaseModel

class Application(BaseModel):
    name: str | None = None
    occupation: str | None = None
    monthly_income: float | None = None
    income_basis: str | None = None
    requested_loan: float | None = None
    currency: str | None = None

client = Client(
    host="http://localhost:11434",
    timeout=120
)

def extract_information(text: str) -> Application:
    response = client.chat(
        model="qwen3:4b",
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract information from the supplied text. "
                    "Return null for missing or ambiguous values. "
                    "Do not invent information."
                )
            },
            {"role": "user", "content": text}
        ],
        format=Application.model_json_schema(),
        options={"temperature": 0}
    )

    return Application.model_validate_json(
        response.message.content
    )