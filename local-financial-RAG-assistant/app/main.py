import argparse

from process.orchestration import Orchestrator


def main():
    parser = argparse.ArgumentParser(
        description="Local Financial RAG Assistant"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    index_parser = subparsers.add_parser("index")
    index_parser.add_argument("file_path")

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("query")
    search_parser.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()
    orchestrator = Orchestrator()

    if args.command == "index":
        count = orchestrator.run(args.file_path)

        print(f"Processed chunks: {count}")
        print(f"Stored chunks: {orchestrator.vector_store.count()}")

    elif args.command == "search":
        results = orchestrator.retrieve(
            query=args.query,
            top_k=args.top_k
        )

        for rank, result in enumerate(results, start=1):
            print("-" * 50)
            print(f"Rank: {rank}")
            print(f"Similarity: {result.similarity:.4f}")
            print(f"Source: {result.filename}")
            print(f"Page: {result.page_number}")
            print(f"Text: {result.text}")


if __name__ == "__main__":
    main()