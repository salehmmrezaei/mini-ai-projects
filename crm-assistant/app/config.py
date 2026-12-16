"""Validated local runtime settings from the project .env and environment."""

from pathlib import Path
from typing import Literal

from pydantic import AnyHttpUrl, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_STORAGE_DIR = PROJECT_ROOT / "storage"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_MODEL_DIR = DEFAULT_STORAGE_DIR / "models" / EMBEDDING_MODEL


class AppSettings(BaseSettings):
    """Keep local model selection, request limits and retrieval paths explicit."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8",
        env_ignore_empty=True, extra="ignore", frozen=True,
    )

    data_dir: Path = DEFAULT_DATA_DIR
    storage_dir: Path = DEFAULT_STORAGE_DIR
    model_dir: Path = DEFAULT_MODEL_DIR
    embedding_model: Literal["all-MiniLM-L6-v2"] = EMBEDDING_MODEL
    llm_provider: Literal["ollama"] = "ollama"
    ollama_base_url: AnyHttpUrl = "http://localhost:11434"
    ollama_model: str = Field(default="qwen3:4b", min_length=1)
    ollama_timeout_seconds: float = Field(default=120, gt=0, le=600)
    ollama_num_ctx: int = Field(default=8192, ge=4096, le=32768)
    ollama_num_predict: int = Field(default=1200, ge=128, le=4096)
    answer_num_predict: int = Field(default=1800, ge=256, le=4096)
    context_token_budget: int = Field(default=5500, ge=256)
    retrieval_top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("data_dir", "storage_dir", "model_dir")
    @classmethod
    def resolve_path(cls, value: Path) -> Path:
        """Resolve relative settings against the project instead of the shell directory."""
        return (value if value.is_absolute() else PROJECT_ROOT / value).resolve()

    @model_validator(mode="after")
    def check_context_budget(self) -> "AppSettings":
        """Reserve capacity for instructions and generated tokens in the local window."""
        if self.context_token_budget + self.ollama_num_predict + 1024 > self.ollama_num_ctx:
            raise ValueError("Context budget, output allowance and 1024 reserved tokens exceed OLLAMA_NUM_CTX")
        if self.answer_num_predict + 1024 >= self.ollama_num_ctx:
            raise ValueError("ANSWER_NUM_PREDICT leaves too little room for evidence and instructions")
        return self
