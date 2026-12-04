import json
from pathlib import Path
from statistics import mean


class Reporter:

    @staticmethod
    def extract_metrics(response):

        total_sec = (response.total_duration or 0) / 1e9
        load_sec = (response.load_duration or 0) / 1e9
        gen_sec = (response.eval_duration or 0) / 1e9

        token_count = response.eval_count or 0

        tokens_per_second = (
            token_count / gen_sec if gen_sec > 0 else None
        )

        return {
            "total_duration": total_sec,
            "load_duration": load_sec,
            "generation_duration": gen_sec,
            "prompt_tokens": response.prompt_eval_count,
            "generated_tokens": response.eval_count,
            "tokens_per_second": tokens_per_second,
            "output": response.message.content.strip()
        }

    def report(
        self,
        task_name,
        model_a,
        model_b,
        response_a,
        response_b,
        evaluation,
        resources_a,
        resources_b,
    ):

        print(f"\n{'=' * 60}")
        print(f"TASK: {task_name.upper()}")
        print(f"{'=' * 60}")

        models = [
            (model_a, response_a, evaluation["model_a"], resources_a),
            (model_b, response_b, evaluation["model_b"], resources_b)
        ]

        for model_name, response, result, resources in models:

            metrics = self.extract_metrics(response)

            tps = metrics["tokens_per_second"]
            tps_text = f"{tps:.2f}" if tps is not None else "N/A"

            print(f"\nModel: {model_name}")
            print(f"Total time: {metrics['total_duration']:.2f}s")
            print(f"Load time: {metrics['load_duration']:.2f}s")
            print(f"Generation time: {metrics['generation_duration']:.2f}s")
            print(f"Generated tokens: {metrics['generated_tokens']}")
            print(f"Tokens per second: {tps_text}")
            print(f"Average system CPU: {resources['average_cpu_percent']:.2f}%")
            print(f"Baseline system RAM: {resources['baseline_ram_mib']:.2f} MiB")
            print(f"Peak system RAM: {resources['peak_ram_mib']:.2f} MiB")
            print(f"Peak system RAM increase: {resources['peak_ram_increase_mib']:.2f} MiB")
            print(f"Quality score: {result['score']:.2%}")
            print(f"Passed: {result['passed']}")
            print(f"\nOutput:\n{metrics['output']}")
            print("-" * 60)

    def report_summary(self, results, model_a, model_b):

        if not results:
            raise ValueError("No benchmark results available.")

        summary = {}

        models = [
            (model_a, "response_a", "model_a", "resources_a"),
            (model_b, "response_b", "model_b", "resources_b")
        ]

        for model_name, response_key, evaluation_key, resource_key in models:

            metrics = [
                self.extract_metrics(result[response_key])
                for result in results
            ]

            evaluations = [
                result["evaluation"][evaluation_key]
                for result in results
            ]

            resources = [result[resource_key] for result in results]

            valid_throughputs = [
                metric["tokens_per_second"]
                for metric in metrics
                if metric["tokens_per_second"] is not None
            ]

            passed_tasks = sum(
                evaluation["passed"]
                for evaluation in evaluations
            )

            summary[model_name] = {
                "total_tasks": len(results),
                "passed_tasks": passed_tasks,
                "pass_rate": passed_tasks / len(results),
                "average_score": mean(
                    evaluation["score"]
                    for evaluation in evaluations
                ),
                "average_duration": mean(
                    metric["total_duration"]
                    for metric in metrics
                ),
                "average_load_duration": mean(
                    metric["load_duration"]
                    for metric in metrics
                ),
                "mean_task_average_cpu_percent": mean(
                    item["average_cpu_percent"] for item in resources
                ),
                "average_baseline_ram_mib": mean(
                    item["baseline_ram_mib"] for item in resources
                ),
                "max_peak_ram_mib": max(
                    item["peak_ram_mib"] for item in resources
                ),
                "average_peak_ram_increase_mib": mean(
                    item["peak_ram_increase_mib"] for item in resources
                ),
                "average_tokens_per_second": (
                    mean(valid_throughputs)
                    if valid_throughputs else None
                )
            }

        print(f"\n{'=' * 60}")
        print("FINAL BENCHMARK SUMMARY")
        print(f"{'=' * 60}")

        for model_name, metrics in summary.items():

            tps = metrics["average_tokens_per_second"]
            tps_text = f"{tps:.2f}" if tps is not None else "N/A"

            print(f"\nModel: {model_name}")
            print(f"Total tasks: {metrics['total_tasks']}")
            print(f"Passed tasks: {metrics['passed_tasks']}")
            print(f"Pass rate: {metrics['pass_rate']:.2%}")
            print(f"Average quality: {metrics['average_score']:.2%}")
            print(f"Average duration: {metrics['average_duration']:.2f}s")
            print(f"Average load time: {metrics['average_load_duration']:.2f}s")
            print(f"Average tokens/sec: {tps_text}")
            print(f"Mean task average system CPU: {metrics['mean_task_average_cpu_percent']:.2f}%")
            print(f"Average baseline system RAM: {metrics['average_baseline_ram_mib']:.2f} MiB")
            print(f"Maximum peak system RAM: {metrics['max_peak_ram_mib']:.2f} MiB")
            print(f"Average peak system RAM increase: {metrics['average_peak_ram_increase_mib']:.2f} MiB")

        return summary

    def export_json(
        self,
        results,
        summary,
        model_a,
        model_b,
        output_path="reports/benchmark_results.json"
    ):

        report = {
            "summary": summary,
            "tasks": []
        }

        for result in results:

            report["tasks"].append({
                "task_name": result["task"],
                "models": {
                    model_a: {
                        "metrics": self.extract_metrics(
                            result["response_a"]
                        ),
                        "resources": result["resources_a"],
                        "evaluation": result["evaluation"]["model_a"]
                    },
                    model_b: {
                        "metrics": self.extract_metrics(
                            result["response_b"]
                        ),
                        "resources": result["resources_b"],
                        "evaluation": result["evaluation"]["model_b"]
                    }
                }
            })

        path = Path(output_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)

        print(f"\nReport saved to: {path}")

        return path
