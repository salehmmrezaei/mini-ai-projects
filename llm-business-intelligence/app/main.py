from pathlib import Path

from process.orchestration import Orchestrator


def main():
    file_path = str(Path(__file__).resolve().parents[1] / "data" / "test.txt")
    user_request = input("What would you like to do? ")

    orchestrator = Orchestrator()
    response = orchestrator.run(file_path, user_request)
    print(response)


if __name__ == "__main__":
    main()
