import json
import re

from tasks import EXPECTED_OUTPUTS


class Evaluator:

    def evaluate(self, task_name, response_a, response_b):

        expected_output = EXPECTED_OUTPUTS[task_name]

        evaluation_methods = {
            "classification": self.evaluate_classification,
            "summarization": self.evaluate_summarization,
            "extraction": self.evaluate_extraction,
            "question_answering": self.evaluate_question_answering,
            "reasoning": self.evaluate_reasoning
        }

        evaluate_task = evaluation_methods[task_name]

        return {
            "task_name": task_name,
            "model_a": evaluate_task(
                response_a.message.content, expected_output
            ),
            "model_b": evaluate_task(
                response_b.message.content, expected_output
            )
        }

    def evaluate_classification(self, response, expected_output):

        passed = (
            response.strip().lower() ==
            expected_output.strip().lower()
        )

        return {
            "score": float(passed),
            "passed": passed
        }

    def evaluate_extraction(self, response, expected_output):

        try:
            actual_output = json.loads(response)

        except json.JSONDecodeError:
            return {
                "score": 0.0,
                "passed": False,
                "valid_json": False
            }

        if not isinstance(actual_output, dict):
            return {
                "score": 0.0,
                "passed": False,
                "valid_json": True
            }

        correct_fields = 0

        for key, expected_value in expected_output.items():

            actual_value = actual_output.get(key)

            if isinstance(expected_value, list):
                if (
                    isinstance(actual_value, list)
                    and all(isinstance(item, str) for item in actual_value)
                    and sorted(actual_value) == sorted(expected_value)
                ):
                    correct_fields += 1

            elif actual_value == expected_value:
                correct_fields += 1

        score = correct_fields / len(expected_output)
        valid_schema = actual_output.keys() == expected_output.keys()

        return {
            "score": score,
            "passed": score == 1.0 and valid_schema,
            "valid_json": True,
            "valid_schema": valid_schema,
            "correct_fields": correct_fields
        }

    def evaluate_question_answering(self, response, expected_output):

        answers = [
            re.sub(r"^\d+[.)]\s*", "", line.strip())
            for line in response.splitlines()
            if line.strip()
        ]

        correct_answers = 0

        for actual, expected in zip(answers, expected_output):

            if actual.lower().rstrip(".") == expected.lower():
                correct_answers += 1

        score = correct_answers / len(expected_output)

        return {
            "score": score,
            "passed": (
                score == 1.0
                and len(answers) == len(expected_output)
            ),
            "correct_answers": correct_answers
        }

    def evaluate_reasoning(self, response, expected_output):

        lines = response.strip().splitlines()
        final_line = lines[-1] if lines else ""

        numbers = re.findall(r"-?\d+(?:\.\d+)?", final_line)

        passed = (
            bool(numbers)
            and float(numbers[-1]) == expected_output
        )

        return {
            "score": float(passed),
            "passed": passed
        }

    def evaluate_summarization(self, response, expected_output):

        normalized_response = response.lower()

        fact_patterns = [
            r"four.day workweek|4.day workweek",
            r"productivity.*?15\s*%",
            r"costs.*?8\s*%",
            r"satisfaction.*?(improved|increased|rose)",
            r"permanent"
        ]

        matched_facts = [
            fact
            for fact, pattern in zip(expected_output, fact_patterns)
            if re.search(pattern, normalized_response)
        ]

        score = len(matched_facts) / len(expected_output)

        sentences = [
            sentence
            for sentence in re.split(r"[.!?]+", response)
            if sentence.strip()
        ]

        valid_length = 1 <= len(sentences) <= 2

        return {
            "score": score,
            "passed": score == 1.0 and valid_length,
            "matched_facts": matched_facts,
            "sentence_count": len(sentences),
            "valid_length": valid_length
        }