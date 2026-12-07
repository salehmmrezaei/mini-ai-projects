from schemas import (
    ExtractionSchema,
    QuestionAnswerSchema,
    ReasoningSchema
)

class EvidenceVerificationError(ValueError):
    pass


class EvidenceVerifier:
    def verify_quote(self, quote: str, document: str) -> None:
        if not quote.strip() or quote not in document:
            raise EvidenceVerificationError(f"Invalid evidence: {quote}")

    def verify(self, result, document: str) -> None:
        """
        This implementation verifies the existence of exact quotations,
        not whether those quotations logically support the answer.
        """
        if isinstance(result, ExtractionSchema):
            for field in result.fields:
                if field.value is not None and field.evidence is None:
                    raise EvidenceVerificationError(f"Missing evidence for {field.name}")
                if field.evidence is not None:
                    self.verify_quote(field.evidence.quote, document)

        elif isinstance(result, QuestionAnswerSchema):
            if result.answer is not None and not result.evidence:
                raise EvidenceVerificationError("Answer has no supporting evidence.")

            for evidence in result.evidence:
                self.verify_quote(evidence.quote, document)

        elif isinstance(result, ReasoningSchema):
            if result.conclusion is not None and not result.evidence:
                raise EvidenceVerificationError("Conclusion has no supporting evidence.")

            for evidence in result.evidence:
                self.verify_quote(evidence.quote, document)