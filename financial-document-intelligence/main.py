import json

from orchestrator import Orchestrator
from financial_entity_extractor import FinancialEntityExtractor


orchestrator = Orchestrator()
entity_extractor = FinancialEntityExtractor()

pages = orchestrator.process_document("test.pdf")

financial_entities = entity_extractor.process_document(pages)

result = {
    "page_count": len(pages),
    "financial_entities": financial_entities,
    "pages": pages
}

print(json.dumps(result, indent=4, ensure_ascii=False))