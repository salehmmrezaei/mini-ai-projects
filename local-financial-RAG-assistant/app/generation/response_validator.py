from schemas import (
    ContextSchema,
    LLMOutputSchema,
    RAGResponseSchema
)


class ResponseValidator:

    def insufficient_evidence(self, query: str) -> RAGResponseSchema:
        return RAGResponseSchema(
            question=query,
            answer="Insufficient evidence in the available documents.",
            status="insufficient_evidence",
            claims=[],
            sources=[]
        )

    def validate(self, query: str, output: LLMOutputSchema, context: ContextSchema) -> RAGResponseSchema:
        if output.status == "insufficient_evidence":
            return self.insufficient_evidence(query)

        if not output.claims:
            raise ValueError("Response contains no claims.")

        source_map = {source.source_id: source for source in context.sources}

        used_ids = set()
        answer_parts = []

        for claim in output.claims:

            for source_id in claim.source_ids:

                if source_id not in source_map:
                    raise ValueError(f"Invalid citation: {source_id}")

                used_ids.add(source_id)

            citations = " ".join(
                f"[{source_id}]"
                for source_id in claim.source_ids
            )

            answer_parts.append(f"{claim.text} {citations}")

        if (output.status == "conflicting_evidence" and len(used_ids) < 2):
            raise ValueError("Missing conflicting sources.")

        return RAGResponseSchema(
            question=query,
            answer="\n".join(answer_parts),
            status=output.status,
            claims=output.claims,
            sources=[
                source for source in context.sources
                if source.source_id in used_ids
            ]
        )