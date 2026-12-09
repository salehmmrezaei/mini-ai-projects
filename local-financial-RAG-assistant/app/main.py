from process.orchestration import Orchestrator


def main():
    orchestrator = Orchestrator()

    questions = [
        "Who approves a corporate loan of €750,000?",
        "What is the minimum DSCR?",
        "Who approves a corporate loan of €3,000,000?",
        "How frequently are high-risk corporate borrowers reviewed?",
        "How long are KYC records retained?",
        "What is NovaBank's cryptocurrency investment policy?"
    ]

    for question in questions:
        response = orchestrator.ask(query=question)

        print("=" * 60)
        print(f"Question: {question}")
        print(f"Status: {response.status}")
        print(f"Answer: {response.answer}")

        for source in response.sources:
            print(
                f"[{source.source_id}] "
                f"{source.filename}, page {source.page_number}"
            )


if __name__ == "__main__":
    main()