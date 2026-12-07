from services.input_verification import InputVerification
from llm.client import LLMClient
from config import MODEL_NAME, HOST, TEMPERATURE, TIME_OUT
from llm.prompts import ROUTE_TASK_SYSTEM_PROMPT
from schemas import TaskRouterSchema, TaskResult, FinalOutputSchema
from process.task_registry import TaskRegistry
from services.evidence_verification import EvidenceVerifier
from httpx import TimeoutException
from pydantic import BaseModel, ValidationError
from config import MAX_ATTEMPTS
from services.evidence_verification import EvidenceVerificationError
class Orchestrator:
    def __init__(self):
        self.input_verifier = InputVerification()
        self.llm = LLMClient(model=MODEL_NAME, host=HOST, temperature=TEMPERATURE, timeout=TIME_OUT)
        self.registry = TaskRegistry()
        self.evidence_verifier = EvidenceVerifier()


    def run(self, file_path: str, user_request: str):
        verified_input = self.input_verifier.verify(
            file_path, user_request
        )

        response = self.communicate_with_retry(
            verified_input.user_request,
            ROUTE_TASK_SYSTEM_PROMPT,
            TaskRouterSchema
        )
        if response.clarification_required:
            return FinalOutputSchema(source_file=verified_input.source_file,
                                    user_request=verified_input.user_request,
                                    routing=response,
                                    results=[],
                                    status="clarification_required")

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
            result = self.communicate_with_retry(prompt, system_prompt, schema, verified_input.document_text)
            results.append(TaskResult(
                                task=task_instruction.task,
                                instruction=instruction,
                                result=result))
        return FinalOutputSchema(source_file=verified_input.source_file,
                                user_request=verified_input.user_request,
                                routing=response,
                                results=results,
                                status="completed")


    def communicate_with_retry(self, prompt: str, system_prompt: str, 
                               schema: type[BaseModel], document: str | None = None) -> BaseModel:
        feedback = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                result = self.llm.communicate(
                    prompt,
                    system_prompt + feedback,
                    schema
                )

                if document is not None:
                    self.evidence_verifier.verify(result, document)

                return result

            except (
                ValidationError,
                EvidenceVerificationError,
                TimeoutException
            ) as error:

                print(f"Attempt {attempt}/{MAX_ATTEMPTS} failed.")

                if attempt == MAX_ATTEMPTS:
                    raise

                if isinstance(error, ValidationError):
                    details = error.errors(
                        include_input=False,
                        include_context=False,
                        include_url=False
                    )

                    feedback = f"""
                                    Previous response failed schema validation.
                                    Correct these validation errors: {details}
                                    Return valid JSON conforming to the schema.
                                """

                elif isinstance(error, EvidenceVerificationError):
                    feedback = """
                                    Previous response contained missing or invalid evidence.
                                    Use exact quotations from the original document.
                                    Never invent evidence.
                                """

                elif isinstance(error, TimeoutException):
                    pass