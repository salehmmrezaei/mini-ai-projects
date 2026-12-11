from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import (
    DEFAULT_EMBEDDING_MODEL, DEFAULT_LLM_MODEL, DEFAULT_RERANKER_MODEL,
    MONEY_QUANTUM, MONEY_ROUNDING, PROJECT_ROOT, Settings,
)


def test_defaults_preserve_selected_models_and_original_inputs():
    settings = Settings()
    assert settings.router_model == settings.generator_model == DEFAULT_LLM_MODEL == "qwen3:4b"
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert settings.reranker_model == DEFAULT_RERANKER_MODEL
    assert settings.transactions_path == PROJECT_ROOT / "data/transactions.csv"
    assert settings.customers_path == PROJECT_ROOT / "data/customers.csv"
    assert settings.fx_rates_path == PROJECT_ROOT / "data/fx_rates.csv"
    assert settings.policies_path == PROJECT_ROOT / "data/policies.pdf"
    assert settings.requests_path == PROJECT_ROOT / "data/user_requests.json"
    assert settings.dirty_transactions_path.parent == PROJECT_ROOT / "data/edge_cases"
    assert settings.dirty_customers_path.parent == PROJECT_ROOT / "data/edge_cases"
    assert settings.temperature == 0
    assert settings.think is False
    assert settings.local_files_only is True
    assert settings.enable_reranker is False
    assert str(MONEY_QUANTUM) == "0.01"
    assert MONEY_ROUNDING == "ROUND_HALF_UP"


def test_paths_do_not_depend_on_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert Settings().data_dir == PROJECT_ROOT / "data"
    settings = Settings(project_root=tmp_path, data_dir=Path("inputs"))
    assert settings.transactions_path == tmp_path / "inputs/transactions.csv"
    assert not (tmp_path / "inputs").exists()
    assert not (tmp_path / "data").exists()


def test_environment_overrides_are_typed_and_router_is_independent():
    settings = Settings.from_env({
        "FINRISK_ROUTER_MODEL": "qwen3:4b",
        "FINRISK_ROUTER_TIMEOUT_SECONDS": "12.5",
        "FINRISK_MAX_RETRIES": "2",
        "FINRISK_ENABLE_KEYWORD_SEARCH": "true",
        "FINRISK_LOCAL_FILES_ONLY": "true",
        "UNRELATED_SETTING": "ignored",
    })
    assert settings.router_timeout_seconds == 12.5
    assert settings.generator_timeout_seconds == 60
    assert settings.max_retries == 2
    assert settings.enable_keyword_search is True
    changed = Settings.from_env({"FINRISK_ROUTER_MODEL": "a-locally-configured-router"})
    assert changed.generator_model == DEFAULT_LLM_MODEL


def test_environment_example_is_valid_and_matches_defaults():
    example = (PROJECT_ROOT / ".env.example").read_text()
    values = dict(line.split("=", 1) for line in example.splitlines()
                  if line and not line.startswith("#"))
    assert Settings.from_env(values) == Settings()


@pytest.mark.parametrize("host", [
    "https://example.com", "http://192.168.1.1:11434", "file:///tmp/ollama",
    "http://localhost:11434/api", "http://user:secret@localhost:11434",
    "http://localhost:11434?token=secret", "http://localhost:11434#fragment",
    "http://localhost:0", "http://localhost:70000",
])
def test_remote_or_malformed_ollama_hosts_are_rejected(host):
    with pytest.raises(ValidationError):
        Settings(ollama_host=host)


@pytest.mark.parametrize("host", ["http://localhost:11434", "http://127.0.0.1:11434", "http://[::1]:11434/"])
def test_loopback_ollama_hosts_are_allowed(host):
    assert Settings(ollama_host=host).ollama_host == host.rstrip("/")


@pytest.mark.parametrize("overrides", [
    {"router_timeout_seconds": 0}, {"generator_timeout_seconds": 121},
    {"max_retries": 3}, {"temperature": float("nan")}, {"temperature": 1.1},
    {"router_model": " "}, {"generator_model": " qwen3:4b"},
    {"context_budget_tokens": 2000}, {"default_result_limit": 101, "max_result_rows": 100},
    {"local_files_only": False}, {"retrieval_top_k": 0}, {"log_level": "verbose"},
    {"data_dir": ""}, {"embedding_model_path": " "},
])
def test_invalid_settings_fail_early(overrides):
    with pytest.raises(ValidationError):
        Settings(**overrides)


def test_unknown_environment_key_is_not_silently_ignored():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        Settings.from_env({"FINRISK_ROUTER_MODLE": "qwen3:4b"})


def test_runtime_model_downloads_cannot_be_enabled():
    with pytest.raises(ValueError, match="must remain true"):
        Settings.from_env({"FINRISK_LOCAL_FILES_ONLY": "false"})


def test_settings_are_immutable():
    with pytest.raises(ValidationError, match="frozen_instance"):
        Settings().router_model = "different-model"
