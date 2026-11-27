# Settings placeholder
# Configure environment variables, API keys, etc.
import os
from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys
    huggingfacehub_api_token: str = Field(..., alias="HUGGINGFACEHUB_API_TOKEN")
    langsmith_api_key: str | None = Field(default=None, alias="LANGSMITH_API_KEY")
    langsmith_tracing: bool = Field(default=False, alias="LANGSMITH_TRACING")
    langsmith_project: str = Field(default="ai-tutor-prototype", alias="LANGSMITH_PROJECT")

    # Models
    tutor_llm_repo_id: str = Field(default="Qwen/Qwen2.5-72B-Instruct", alias="TUTOR_LLM_REPO_ID")
    router_llm_repo_id: str = Field(default="Qwen/Qwen2.5-7B-Instruct", alias="ROUTER_LLM_REPO_ID")
    embedding_model_id: str = Field(default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL_ID")
    reranker_model_id: str = Field(default="BAAI/bge-reranker-base", alias="RERANKER_MODEL_ID")

    # Storage
    environment: str = Field(default="dev", alias="ENVIRONMENT")
    vector_store_path: str = Field(default="./data/vector_store", alias="VECTOR_STORE_PATH")
    sqlite_checkpoint_db: str = Field(default="./data/tutor_checkpoints.db", alias="SQLITE_CHECKPOINT_DB")
    postgres_uri: str | None = Field(default=None, alias="POSTGRES_URI")

    def export_runtime_env(self) -> None:
        """Syncs keys into os.environ so HuggingFace and LangSmith SDKs pick them up automatically."""
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = self.huggingfacehub_api_token
        if self.langsmith_tracing and self.langsmith_api_key:
            os.environ["LANGSMITH_TRACING"] = "true"
            os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key
            os.environ["LANGSMITH_PROJECT"] = self.langsmith_project


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.export_runtime_env()
    return settings