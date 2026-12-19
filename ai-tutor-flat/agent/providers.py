from functools import lru_cache
from pathlib import Path
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from agent.settings import get_settings


@lru_cache
def get_tutor_llm() -> ChatHuggingFace:
    """Primary conversational teacher model via Hugging Face Inference API."""
    settings = get_settings()
    endpoint = HuggingFaceEndpoint(
        repo_id=settings.tutor_llm_repo_id,
        task="text-generation",
        max_new_tokens=512,
        temperature=0.5,
        repetition_penalty=1.08,
        huggingfacehub_api_token=settings.huggingfacehub_api_token,
    )
    return ChatHuggingFace(llm=endpoint)


@lru_cache
def get_router_llm() -> ChatHuggingFace:
    """Fast, low-temperature model for intent/misconception classification."""
    settings = get_settings()
    endpoint = HuggingFaceEndpoint(
        repo_id=settings.router_llm_repo_id,
        task="text-generation",
        max_new_tokens=256,
        temperature=0.1,
        huggingfacehub_api_token=settings.huggingfacehub_api_token,
    )
    return ChatHuggingFace(llm=endpoint)


@lru_cache
def get_embeddings() -> HuggingFaceEndpointEmbeddings:
    """Cloud-hosted embeddings via Hugging Face API (no local PyTorch required)."""
    settings = get_settings()
    return HuggingFaceEndpointEmbeddings(
        model=settings.embedding_model_id,
        huggingfacehub_api_token=settings.huggingfacehub_api_token,
    )


def load_vector_store() -> FAISS | None:
    settings = get_settings()
    index_dir = Path(settings.vector_store_path)
    if not index_dir.exists():
        return None
    return FAISS.load_local(
        str(index_dir),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )