from orchestrator import Orchestrator
import json


orchestrator = Orchestrator()

results = orchestrator.process_document("test.pdf")

print(json.dumps(results, indent=4, ensure_ascii=False))