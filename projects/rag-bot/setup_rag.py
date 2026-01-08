import argparse
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()


# Configuration
DEFAULT_PDF_PATH = "data/metro_field_notes.pdf"
DEFAULT_INDEX_PATH = "faiss_index"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def parse_args():
    parser = argparse.ArgumentParser(description="Build a FAISS index from a PDF.")
    parser.add_argument(
        "--pdf",
        default=DEFAULT_PDF_PATH,
        help="Path to the PDF to index (default: data/sample.pdf).",
    )
    parser.add_argument(
        "--index-dir",
        default=DEFAULT_INDEX_PATH,
        help="Directory to store the FAISS index (default: faiss_index).",
    )
    return parser.parse_args()


def load_and_process_pdf(pdf_path):
    """Load PDF and split into chunks with metadata preservation"""
    print("Loading PDF document...")
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    print(f"Loaded {len(documents)} pages")
    
    # Split documents into smaller chunks while preserving page information
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    
    # Enhance metadata with chunk IDs for better tracking
    for idx, chunk in enumerate(chunks):
        chunk.metadata['chunk_id'] = idx
        chunk.metadata['source_file'] = pdf_path
        
    print(f"Created {len(chunks)} text chunks")
    return chunks

def create_vector_store(chunks, index_path):
    """FAISS vector store with OpenAI embeddings"""
    print("Creating embeddings with OpenAI...")
    
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",  # Cost-effective and performant
        openai_api_key=OPENAI_API_KEY
    )
    
    # FAISS vector store
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    # Save the vector store locally
    vectorstore.save_local(index_path)
    print(f"Vector store saved to {index_path}")
    
    return vectorstore

def main():
    """Main entry point"""
    args = parse_args()
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY environment variable is missing")
    
    # Load and process PDF
    chunks = load_and_process_pdf(args.pdf)
    
    # Vector store creation and save
    create_vector_store(chunks, args.index_dir)
    
    print("\nRAG system initialization complete.")
    print(f"Total chunks indexed: {len(chunks)}")
    print(f"FAISS index saved at: {args.index_dir}")

if __name__ == "__main__":
    main()
