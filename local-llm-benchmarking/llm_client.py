from ollama import chat
from ollama import ChatResponse


def communicate(model_name:str , system_prompt: str, user_prompt: str, response_format, temperature: float):
    response: ChatResponse = chat(
        model = model_name,
        messages = [
            {
                'role': 'system',
                'content': system_prompt
            },
            {
                'role': 'user',
                'content': user_prompt
            }
        ],
        format= response_format,
        options={'temperature': temperature}
    )

    return response