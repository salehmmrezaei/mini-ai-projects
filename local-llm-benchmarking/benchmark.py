from llm_client import communicate
import tasks
import time
from evaluator import Evaluator
from reporter import report


class Benchmark:
    def __init__(self, model_a, model_b):
        self.model_a = model_a
        self.model_b = model_b
        self.evaluator = Evaluator()

    def run_single_task(self, task_name, response_format=None, temperature=0.0):
        system_prompt = getattr(tasks, f"{task_name}_system")
        user_prompt = getattr(tasks, f"{task_name}_user")

        response_a = communicate(
            model_name=self.model_a,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_format=response_format,
            temperature=temperature,
        )

        response_b = communicate(
            model_name=self.model_b,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_format=response_format,
            temperature=temperature,
        )

        evaluation = self.evaluator.evaluate(task_name, response_a, response_b)
        report(task_name, self.model_a, self.model_b, response_a, response_b, evaluation)

        return {
            "task": task_name,
            "response_a": response_a,
            "response_b": response_b,
            "evaluation": evaluation,
        }

    def run_benchmark(self, temperature=0.0):
        results = []
        for task_name in tasks.TASK_NAMES:
            # Enforce JSON output specifically for the extraction task
            fmt = "json" if task_name == "extraction" else None
            result = self.run_single_task(
                task_name=task_name,
                response_format=fmt,
                temperature=temperature,
            )
            results.append(result)
        return results
