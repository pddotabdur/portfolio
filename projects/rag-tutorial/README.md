# rag-tutorial

Minimal RAG pipeline using Chroma for storage with embeddings provided by Ollama or Bedrock.

## Project Snapshot
This project demonstrates a compact ingestion and retrieval loop over a synthetic PDF corpus. Outputs include sample queries and responses built from the included documents.

## Components
- `populate_database.py`: ingestion and persistence into Chroma
- `query_data.py`: query pipeline with a lightweight prompt
- `get_embedding_function.py`: embedding provider selection

## Data and Outputs
- `data/board_game_digest.pdf` and `data/campus_guide.pdf` are fictional documents used for demonstration.
- `outputs/` contains sample queries and responses generated from the synthetic corpus.
