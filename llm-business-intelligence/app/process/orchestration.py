from services.input_verification import InputVerification
from llm.client import LLMClient
from config import MODEL_NAME, HOST, TEMPERATURE, TIME_OUT
from llm.prompts import ROUTE_TASK_SYSTEM_PROMPT
from schemas import TaskRouterSchema
from process.task_registry import TaskRegistry

class Orchestrator:
    def __init__(self):
        self.input_verifier = InputVerification()
        self.llm = LLMClient(model=MODEL_NAME, host=HOST, temperature=TEMPERATURE, timeout=TIME_OUT)
        self.registry = TaskRegistry()


    def run(self, file_path: str, user_request: str):
        verified_input = self.input_verifier.verify(
            file_path, user_request
        )

        response = self.llm.communicate(
            verified_input.user_request,
            ROUTE_TASK_SYSTEM_PROMPT,
            TaskRouterSchema
        )

        if response.clarification_required:
            return response

        results = []

        for task_instruction in response.tasks:
            task_config = self.registry.get(task_instruction.task)

            schema = task_config["output_schema"]
            system_prompt = task_config["system_prompt"]
            instruction = task_instruction.instruction

            prompt = f"""
            Instruction:
            {instruction}

            Document:
            {verified_input.document_text}
            """

            result = self.llm.communicate(
                prompt,
                system_prompt,
                schema
            )

            results.append(result)

        return results