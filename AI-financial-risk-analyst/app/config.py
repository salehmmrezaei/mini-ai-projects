"""Validated configuration; importing this module performs no I/O or inference."""

from __future__ import annotations

import os
from collections.abc import Mapping
from decimal import Decimal, ROUND_HALF_UP
from ipaddress import ip_address
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PREFIX = "FINRISK_"
DEFAULT_LLM_MODEL = "qwen3:4b"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
LOCAL_TIMEZONE = "Europe/Rome"
MONEY_QUANTUM = Decimal("0.01")
MONEY_ROUNDING = ROUND_HALF_UP
DEFAULT_RESULT_LIMIT = 100
MAX_RESULT_ROWS = 1000
MAX_TASKS = 8
ROUTER_PROBE_CONTEXT = 8192
MAX_ROUTER_REQUEST_CHARS = 4000


class Settings(BaseModel):
    """Environment strings are parsed here; application contracts remain strict."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, validate_default=True, allow_inf_nan=False
    )

    project_root: Path = PROJECT_ROOT
    data_dir: Path = Path("data")
    processed_dir: Path = Path("data/processed")
    vector_store_dir: Path = Path("data/vector_store")
    rules_path: Path = Path("rules/compliance_rules.yaml")

    ollama_host: str = "http://127.0.0.1:11434"
    router_prompt_path: Path = Path("app/prompts/task_router.txt")
    router_num_ctx: int = Field(default=ROUTER_PROBE_CONTEXT, ge=512, le=ROUTER_PROBE_CONTEXT)
    router_num_predict: int = Field(default=1024, ge=64, le=2048)
    router_model: str = DEFAULT_LLM_MODEL
    generator_prompt_path: Path = Path("app/prompts/response_generator.txt")
    context_max_claims: int = Field(default=6, ge=1, le=12)
    generator_model: str = DEFAULT_LLM_MODEL
    router_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    generator_timeout_seconds: float = Field(default=60.0, gt=0, le=120)
    max_retries: int = Field(default=1, ge=0, le=2)
    temperature: float = Field(default=0.0, ge=0, le=1)
    think: bool = False
    num_ctx: int = Field(default=2048, ge=512, le=8192)
    num_predict: int = Field(default=512, ge=32, le=2048)
    context_budget_tokens: int = Field(default=1536, ge=128, le=8192)

    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_model_path: Path | None = None
    reranker_model: str = DEFAULT_RERANKER_MODEL
    reranker_model_path: Path | None = None
    local_files_only: Literal[True] = True
    enable_keyword_search: bool = False
    enable_reranker: bool = False
    retrieval_top_k: int = Field(default=4, ge=1, le=20)
    rrf_constant: int = Field(default=60, ge=1, le=1000)

    tesseract_executable: str = "tesseract"
    tessdata_dir: Path | None = None
    ocr_language: str = Field(default="eng", pattern=r"^[a-z]{3}(\+[a-z]{3})*$")
    ocr_dpi: int = Field(default=200, ge=72, le=600)
    default_result_limit: int = Field(default=DEFAULT_RESULT_LIMIT, ge=1, le=MAX_RESULT_ROWS)
    max_result_rows: int = Field(default=MAX_RESULT_ROWS, ge=1, le=MAX_RESULT_ROWS)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator(
        "project_root", "data_dir", "processed_dir", "vector_store_dir", "rules_path",
        "embedding_model_path", "reranker_model_path", "tessdata_dir", "router_prompt_path", "generator_prompt_path", mode="before",
    )
    @classmethod
    def reject_empty_paths(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            raise ValueError("Paths must not be empty; omit optional paths instead")
        return value

    @field_validator("ollama_host")
    @classmethod
    def require_loopback_host(cls, value: str) -> str:
        parsed = urlsplit(value)
        host = parsed.hostname
        try:
            loopback = host == "localhost" or (host is not None and ip_address(host).is_loopback)
        except ValueError:
            loopback = False
        if (
            parsed.scheme not in {"http", "https"}
            or not loopback
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Ollama must use an HTTP(S) loopback URL without credentials or a path")
        if parsed.port is not None and parsed.port < 1:
            raise ValueError("Ollama port must be positive")
        return value.rstrip("/")

    @field_validator(
        "router_model", "generator_model", "embedding_model", "reranker_model", "tesseract_executable"
    )
    @classmethod
    def require_nonblank_setting(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError("Setting must be nonempty and have no surrounding whitespace")
        return value

    @model_validator(mode="after")
    def check_budgets_and_resolve_paths(self) -> Settings:
        if self.context_budget_tokens + self.num_predict > self.num_ctx:
            raise ValueError("Input context budget plus output tokens must fit num_ctx")
        if self.default_result_limit > self.max_result_rows:
            raise ValueError("Default result limit must not exceed max_result_rows")
        root = self.project_root.expanduser().resolve()
        object.__setattr__(self, "project_root", root)
        for name in (
            "data_dir", "processed_dir", "vector_store_dir", "rules_path",
            "embedding_model_path", "reranker_model_path", "tessdata_dir", "router_prompt_path", "generator_prompt_path",
        ):
            path = getattr(self, name)
            if path is not None:
                path = path.expanduser()
                object.__setattr__(self, name, (path if path.is_absolute() else root / path).resolve())
        return self

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """Read FINRISK_* settings explicitly; never load a .env file on import."""
        source = os.environ if environ is None else environ
        values: dict[str, object] = {
            key[len(ENV_PREFIX):].lower(): value for key, value in source.items()
            if key.startswith(ENV_PREFIX)
        }
        # Literal[True] deliberately disallows enabling runtime model downloads.
        if "local_files_only" in values:
            value = values["local_files_only"]
            if not isinstance(value, str) or value.lower() not in {"true", "1"}:
                raise ValueError("FINRISK_LOCAL_FILES_ONLY must remain true")
            values["local_files_only"] = True
        return cls.model_validate(values)

    @property
    def transactions_path(self) -> Path:
        return self.data_dir / "transactions.csv"

    @property
    def customers_path(self) -> Path:
        return self.data_dir / "customers.csv"

    @property
    def fx_rates_path(self) -> Path:
        return self.data_dir / "fx_rates.csv"

    @property
    def policies_path(self) -> Path:
        return self.data_dir / "policies.pdf"

    @property
    def requests_path(self) -> Path:
        return self.data_dir / "user_requests.json"

    @property
    def dirty_transactions_path(self) -> Path:
        return self.data_dir / "edge_cases/transactions_dirty.csv"

    @property
    def dirty_customers_path(self) -> Path:
        return self.data_dir / "edge_cases/customers_dirty.csv"
