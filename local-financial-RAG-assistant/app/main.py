import argparse
from process.orchestration import Orchestrator


def main():
    parser = argparse.ArgumentParser(description="Local Financial RAG Assistant")
    parser.add_argument("file_path")
    args = parser.parse_args()
    orchestrator = Orchestrator()
    count = orchestrator.run(args.file_path)
    print(f"Processed chunks: {count}")
    print(f"Total stored chunks: {orchestrator.vector_store.count()}")

if __name__ == "__main__":
    main()