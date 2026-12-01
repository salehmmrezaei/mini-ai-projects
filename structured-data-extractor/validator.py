from schemas import CustomerLoanRequest

def validate_loan_request(content: str) -> CustomerLoanRequest:
    return CustomerLoanRequest.model_validate_json(content)
