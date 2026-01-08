# rag-bot

PDF-first RAG assistant that builds embeddings, retrieves relevant chunks, and returns citation-ready answers.

## Project Snapshot
This project includes a small synthetic document set, a FAISS-backed retrieval pipeline, and example outputs that show how answers reference page numbers.

## Components
- `app.py`: interactive PDF Q&A with on-the-fly embeddings
- `setup_rag.py`: FAISS index builder for a persistent document store
- `query_rag.py`: retriever and answer generator with page references

## Data and Outputs
- `data/metro_field_notes.pdf` and `data/incident_briefing.pdf` are fictional documents used for demonstration.
- `outputs/` contains sample queries and answers generated from the synthetic corpus.
