from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_url: str = "postgresql://rag:rag@localhost:5432/ragdb"
    anthropic_api_key: str = ""
    llm_model: str = "claude-haiku-5-5"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    top_k_retrieve: int = 20
    top_k_rerank: int = 5

    chunk_size: int = 512
    chunk_overlap: int = 64
