from extractor import extract_customer_loan_data


def main():
    customer_message = """
    My name is Marco Rossi. I earn 2300 euros net
    per month and want a loan of 15000 euros.
    I am a Teacher.
    """

    result = extract_customer_loan_data(customer_message)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()