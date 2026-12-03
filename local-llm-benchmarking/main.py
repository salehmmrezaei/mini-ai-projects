from config import MODEL_A_NAME, MODEL_B_NAME, TEMPERATURE
from benchmark import Benchmark


def main():
    benchmark = Benchmark(
        model_a=MODEL_A_NAME,
        model_b=MODEL_B_NAME
    )

    benchmark.run_benchmark(temperature=TEMPERATURE)


if __name__ == "__main__":
    main()