from process.orchestration import Orchestrator


def main():
    file_path = input("Enter document path: ")
    user_request = input("What would you like to do? ")

    orchestrator = Orchestrator()
    response = orchestrator.run(file_path, user_request)
    print(response)


if __name__ == "__main__":
    main()