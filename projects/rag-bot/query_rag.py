import argparse
import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from typing import Dict, List

# Configuration
DEFAULT_INDEX_PATH = "faiss_index"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Enhanced prompt template with citation requirements
PROMPT_TEMPLATE = """You are a helpful assistant. The following context supports the answer.

Context:
{context}

Question: {input}

Answer scope: context only. If the context is insufficient, indicate that. Page numbers appear in parentheses when available.

Answer:"""

def load_vector_store(index_path):
    """Load the existing FAISS vector store"""
    print("Loading FAISS vector store...")
    
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )
    
    vectorstore = FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True
    )
    
    print("Vector store loaded successfully")
    return vectorstore

def extract_page_references(docs) -> List[Dict]:
    """Extract page numbers and source information from retrieved documents"""
    references = []
    seen_pages = set()
    
    for doc in docs:
        page = doc.metadata.get('page', 'Unknown')
        source = doc.metadata.get('source', 'Unknown')
        
        # Avoid duplicate page references
        if page not in seen_pages:
            references.append({
                'page': page + 1 if isinstance(page, int) else page,  # Pages are 0-indexed
                'source': source,
                'content_preview': doc.page_content[:150] + "..."
            })
            seen_pages.add(page)
    
    return sorted(references, key=lambda x: x['page'] if isinstance(x['page'], int) else 0)

def create_rag_chain(retriever, llm):
    """RAG chain via LCEL method"""
    # 1. Define the prompt using ChatPromptTemplate
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    
    # 2. Document chain (combines retrieved docs with LLM)
    document_chain = create_stuff_documents_chain(llm, prompt)
    
    # 3. Retrieval chain (retrieves docs + generates answer)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    
    return retrieval_chain

def query_rag(query_text: str, index_path: str, k: int = 4) -> Dict:
    """Query the RAG system using LCEL and return answer with references"""
    
    # Load vector store
    vectorstore = load_vector_store(index_path)
    
    # Retriever configuration
    print(f"Searching for: '{query_text}'")
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    
    # Initialize LLM
    llm = ChatOpenAI(
        model="gpt-4o-mini",  # Cost-effective and capable
        temperature=0,
        openai_api_key=OPENAI_API_KEY
    )
    
    # RAG chain via LCEL
    retrieval_chain = create_rag_chain(retriever, llm)
    
    # Invoke the chain with proper input format
    print("Generating answer...")
    response = retrieval_chain.invoke({"input": query_text})
    
    # Extract references from context documents
    references = extract_page_references(response["context"])
    
    return {
        "query": query_text,
        "answer": response["answer"],
        "references": references,
        "context_documents": response["context"]
    }

def format_output(result: Dict) -> str:
    """Format the output with answer and references"""
    output = []
    output.append("=" * 80)
    output.append("ANSWER")
    output.append("=" * 80)
    output.append(result["answer"])
    output.append("\n" + "=" * 80)
    output.append("REFERENCES")
    output.append("=" * 80)
    
    if result["references"]:
        for ref in result["references"]:
            output.append(f"\nPage {ref['page']}")
            output.append(f"   Preview: {ref['content_preview']}")
    else:
        output.append("\nNo specific page references found.")
    
    output.append("\n" + "=" * 80)
    
    return "\n".join(output)

def interactive_mode(index_path, k):
    """Interactive mode loop for multiple queries"""
    print("\n" + "=" * 80)
    print("RAG - INTERACTIVE MODE")
    print("=" * 80)
    print("Exit commands: quit, exit, q\n")
    
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY environment variable is missing")
    
    while True:
        try:
            query = input("Question: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            if not query:
                continue
            
            # Query the RAG system
            result = query_rag(query, index_path, k)
            
            # Print formatted output
            print("\n" + format_output(result))
            print()
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {str(e)}\n")

def main():
    """Main query function with CLI support"""
    parser = argparse.ArgumentParser(
        description="Query a FAISS-backed RAG index using LCEL"
    )
    parser.add_argument(
        "query", 
        type=str,
        nargs='?',
        help="Your question (optional for interactive mode)"
    )
    parser.add_argument(
        "--index-dir",
        default=DEFAULT_INDEX_PATH,
        help="Directory with the FAISS index (default: faiss_index)",
    )
    parser.add_argument(
        "-k", 
        type=int, 
        default=4, 
        help="Number of relevant chunks to retrieve (default: 4)"
    )
    parser.add_argument(
        "-i", 
        "--interactive",
        action="store_true",
        help="Interactive mode"
    )
    
    args = parser.parse_args()
    
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY environment variable is missing")
    
    # Interactive mode
    if args.interactive or not args.query:
        interactive_mode(args.index_dir, args.k)
        return
    
    # Single query mode
    result = query_rag(args.query, args.index_dir, args.k)
    
    # Print formatted output
    print("\n" + format_output(result))
    
    return result

if __name__ == "__main__":
    main()
