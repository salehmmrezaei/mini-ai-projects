"""Prepare financial data/rules; policy models and indexing are lazy and explicit."""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING
import logging
import time
from app.config import Settings
from app.data_processing.loader import load_financial_data
from app.data_processing.preprocessor import ProcessedFinancialData, preprocess_financial_data
from app.analysis.rule_loader import load_rules
from app.schemas import RuleSet, PolicyReference
if TYPE_CHECKING:
    from app.retrieval.policy_retriever import PolicyRetriever
logger = logging.getLogger(__name__)

@dataclass
class ApplicationState:
    settings: Settings
    data: ProcessedFinancialData
    rules: RuleSet
    retriever: PolicyRetriever | None = None

    def get_retriever(self) -> PolicyRetriever:
        if self.retriever is None:
            from app.retrieval.policy_retriever import PolicyRetriever
            self.retriever = PolicyRetriever(self.settings)
        return self.retriever

    def exact_evidence(self, rule_ids: list[str]) -> list[PolicyReference]:
        from app.retrieval.policy_retriever import exact_rule_evidence
        return exact_rule_evidence(self.rules, rule_ids, self.settings.policies_path)


def initialize(settings: Settings | None = None, *, index_policies: bool = False) -> ApplicationState:
    started = time.perf_counter()
    settings = settings or Settings.from_env()
    state = ApplicationState(settings, preprocess_financial_data(load_financial_data(settings)), load_rules(settings=settings))
    if index_policies:
        state.get_retriever().index()
    logger.info('initialization_completed', extra={'event': 'initialization_completed', 'status': state.data.status,
                                                  'duration_seconds': time.perf_counter() - started})
    return state
