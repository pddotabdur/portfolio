import argparse
import os
import sys
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

PROMPT_TEMPLATE = """
The answer is based only on the following context.
Each sentence includes page citations like (Page: X). When information spans pages, citations list all pages, e.g., (Page: X, Y).

Context:
{context}

---

Question: {question}
Answer:
"""

def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY is not set.")
        sys.exit(1)

    # CLI parser for PDF path
    parser = argparse.ArgumentParser(description="Chat with a PDF file using OpenAI.")
    parser.add_argument("pdf_path", type=str, help="The path to the PDF file.")
    args = parser.parse_args()

    if not os.path.exists(args.pdf_path):
        print(f"Error: File not found at '{args.pdf_path}'")
        sys.exit(1)

    print(f"Processing PDF: {args.pdf_path} ...")
    
    # Load the PDF
    loader = PyPDFLoader(args.pdf_path)
    # Page numbers are 0-indexed by default, load_and_split adds 'page' metadata
    documents = loader.load()
    
    # Increment page numbers to be 1-indexed for user-friendly citations
    for doc in documents:
        doc.metadata["page"] = doc.metadata.get("page", 0) + 1

    # Split the documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(documents)
    
    if not chunks:
        print("Error: Could not load or split any text from the PDF.")
        sys.exit(1)
        
    print(f"Loaded and split the PDF into {len(chunks)} chunks.")

    # --- 3. Embed and Store in Vector DB ---
    
    # Initialize OpenAI embeddings
    embeddings = OpenAIEmbeddings(openai_api_key=api_key)

    # In-memory vector store via Chroma
    # Embeddings are computed for chunks to populate the vector store
    print("Embedding documents and creating vector store...")
    vector_store = Chroma.from_documents(documents=chunks, embedding=embeddings)

    # Retriever configuration
    retriever = vector_store.as_retriever(search_kwargs={"k": 5}) # Retrieve top 5 chunks

    # --- 4. Define the RAG Chain (LCEL) ---

    # Initialize the OpenAI Chat model
    # Using "gpt-4o-mini" as it is fast, capable, and cost-effective
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=api_key)

    # Prompt from template
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    def format_context(docs):
        """
        Prepares the context string for the prompt, including page numbers.
        """
        return "\n\n---\n\n".join(
            f"Page: {doc.metadata.get('page')}\nContent: {doc.page_content}"
            for doc in docs
        )

    # Build the RAG chain using LCEL (LangChain Expression Language)
    rag_chain = (
        {
            "context": retriever | format_context, # Retrieve docs, then format them
            "question": RunnablePassthrough()      # Pass the original question through
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    print("\nPDF processed. Interactive session ready.")
    print("Exit commands: exit, quit.")
    print("-" * 50)

    # --- 5. Q&A interface loop ---
    
    try:
        while True:
            # Get user input
            question = input("Question: ")
            
            if question.lower() in ["exit", "quit"]:
                print("Exiting...")
                break
            
            if not question.strip():
                continue

            # Stream the response
            print("\nAnswer:")
            full_response = ""
            for chunk in rag_chain.stream(question):
                print(chunk, end="", flush=True)
                full_response += chunk
            print("\n" + "-" * 50)

    except KeyboardInterrupt:
        print("\nExiting...")

if __name__ == "__main__":
    main()
