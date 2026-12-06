from orchestrator import Orchestrator
from document_classifier import DocumentClassifier
from llm_entity_extractor import LLMEntityExtractor


def main():
    orchestrator = Orchestrator()
    classifier = DocumentClassifier()
    extractor = LLMEntityExtractor()

    # 1. Process document
    pages = orchestrator.process_document("test.pdf")

    # 2. Classify document
    classification = classifier.classify(pages)

    print("Document classification:")
    print(classification.model_dump_json(indent=4))

    document_type = classification.document_type

    if document_type == "unknown":
        print("Unable to classify document.")
        return

    # 3. Extract structured information
    financial_data = extractor.process_document(
        pages=pages,
        document_type=document_type
    )

    # 4. Display structured output
    print("\nExtracted financial information:")
    print(financial_data.model_dump_json(indent=4))


if __name__ == "__main__":
    main()
