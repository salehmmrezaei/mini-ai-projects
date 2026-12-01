from ollama import ChatResponse
from ollama import chat


def communicate(
    system_message: str,
    user_message: str,
    response_format: dict,
    options: dict
) -> str:
    response: ChatResponse = chat(
        model='llama3.2',
        messages=[
            {
            'role': 'system',
            'content': system_message,
            },
            {
                'role': 'user',
                'content': user_message
            }
        ],
        format = response_format,
        options = options
        )

    return response.message.content