from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    anthropic_api_key: str
    model: str = "claude-haiku-4-5-20251001"

    database_url: str = "postgresql://financegpt:financegpt@localhost:5432/financegpt"
    redis_url: str = "redis://localhost:6379"

    chroma_host: str = "localhost"
    chroma_port: int = 8001

    mlflow_tracking_uri: str = "http://localhost:5001"

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    embedding_model: str = "all-MiniLM-L6-v2"

    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k_retrieve: int = 30
    top_k_rerank: int = 8

    documents_dir: Path = Path("/app/documents")

    model_config = {
        "env_file": ".env",
        "extra": "ignore",
        "env_file_encoding": "utf-8",
    }


settings = Settings()
