from pathlib import Path
from process.orchestration import Orchestrator
from services.exporter import JSONExporter


def main():
    root = Path(__file__).resolve().parents[1]

    file_path = root / "data" / "test.txt"
    output_path = root / "outputs" / "result.json"

    user_request = input("What would you like to do? ")

    orchestrator = Orchestrator()
    exporter = JSONExporter()

    response = orchestrator.run(str(file_path), user_request)

    saved_path = exporter.export(response, output_path)

    print(response.model_dump_json(indent=4))
    print(f"Result saved to: {saved_path}")


if __name__ == "__main__":
    main()