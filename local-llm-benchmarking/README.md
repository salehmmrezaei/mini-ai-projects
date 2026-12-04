# Local LLM Benchmarking

A Python application for comparing locally running Large Language Models (LLMs) using Ollama. The project evaluates response quality, inference performance, and system resource consumption without relying on external APIs.

## Features

- Local integration of Llama 3.2 and Qwen3 4B.
- Configurable inference parameters.
- Automated, task-specific quality evaluation.
- Inference latency and token throughput measurement.
- CPU and RAM monitoring using `psutil`.
- Structured JSON benchmark reports.
- Offline execution after model downloads.

## Benchmark Tasks

- Text summarization
- Information extraction
- Classification
- Question answering
- Logical reasoning

## Technology Stack

Python, Ollama, Pydantic, HTTPX, psutil.

## Installation

Install dependencies from the repository root:

```bash
pip install -r requirements.txt
```

Download the required models:

```bash
ollama pull llama3.2
ollama pull qwen3:4b
```

## Usage

```bash
cd local-llm-benchmarking
python main.py
```

Results are displayed in the terminal and exported to `reports/benchmark_results.json`.

## Benchmark Results

| Metric                    | Llama 3.2 | Qwen3 4B   |
| ------------------------- | --------- | ---------- |
| Average quality           | 85.33%    | 100%       |
| Pass rate                 | 40%       | 100%       |
| Average duration          | 5.46s     | 35.12s     |
| Average tokens/sec        | 44.60     | 28.76      |
| Mean system CPU           | 24.82%    | 18.20%     |
| Average peak RAM increase | 0.72 MiB  | 342.58 MiB |

## Conclusion

Llama 3.2 demonstrated faster inference, while Qwen3 4B achieved higher response accuracy on the selected benchmark tasks.

## Limitations

- Limited benchmark dataset.
- Rule-based quality evaluation.
- System-wide resource monitoring rather than model-specific consumption.
- Performance depends on hardware and inference configuration.

## Learning Objectives

Understand local LLM integration, automated evaluation, resource monitoring, and the trade-offs between model accuracy and inference performance.
