import os
from langchain_community.embeddings.ollama import OllamaEmbeddings
from langchain_community.embeddings.bedrock import BedrockEmbeddings


def get_embedding_function():
    provider = os.getenv("EMBEDDINGS_PROVIDER", "ollama").lower()
    if provider == "bedrock":
        profile = os.getenv("AWS_PROFILE", "default")
        region = os.getenv("AWS_REGION", "us-east-1")
        return BedrockEmbeddings(
            credentials_profile_name=profile,
            region_name=region,
        )

    model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    return OllamaEmbeddings(model=model)
