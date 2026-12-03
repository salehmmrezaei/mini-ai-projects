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

        answers = {
            int(number): answer.strip().lower().rstrip(".")
            for number, answer in re.findall(
                r"^\s*(\d+)[.)]\s*(.+)$",
                response,
                re.MULTILINE
            )
        }

        patterns = [
            r"(?:the )?engineering(?: department)?",
            r"(?:the engineering department is managed by )?sarah",
            r"insufficient information(?::.*)?"
        ]

        correct_answers = sum(
            bool(re.fullmatch(pattern, answers.get(i, "")))
            for i, pattern in enumerate(patterns, start=1)
        )

        score = correct_answers / len(expected_output)

        return {
            "score": score,
            "passed": score == 1.0,
            "correct_answers": correct_answers
        }


    def evaluate_reasoning(self, response, expected_output):

        parts = re.split(
            r"final answer\s*[:*]*",
            response,
            flags=re.IGNORECASE
        )

        final_answer = (
            parts[-1] if len(parts) > 1
            else response.strip().split("\n")[-1]
        )

        final_answer = final_answer.strip()
        final_answer = final_answer.strip("$*").strip()

        boxed = re.fullmatch(
            r"\\boxed\{\s*(-?\d+(?:\.\d+)?)\s*\}",
            final_answer
        )

        if boxed:
            final_answer = boxed.group(1)

        try:
            passed = float(final_answer) == expected_output
        except ValueError:
            passed = False

        return {
            "score": float(passed),
            "passed": passed
        }


    def evaluate_summarization(self, response, expected_output):

        normalized_response = response.lower()

        fact_patterns = [
            r"(?:four|4)[ -]day workweek",
            r"productivity.*?15\s*%|15\s*%.*?productivity",
            r"costs.*?8\s*%|8\s*%.*?costs",
            r"satisfaction.*?(?:improv|increas|rose)"
            r"|(?:improv|increas|rose).*?satisfaction",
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