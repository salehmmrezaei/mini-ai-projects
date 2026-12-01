from schemas import CustomerLoanRequest
from validator import validate_loan_request
from chat import communicate


def extract_customer_loan_data(message: str) -> CustomerLoanRequest:
    if not message.strip():
        raise ValueError("Customer message cannot be empty.")

    system_message = (                
            "Extract customer loan information. "
            "Return null for unknown information. "
            "Do not invent values."
            )
    user_message = message
    response_format = CustomerLoanRequest.model_json_schema()
    options = {"temperature": 0}
    result = communicate(system_message, user_message, response_format, options)
    validated_result = validate_loan_request(result)
    return validated_result

