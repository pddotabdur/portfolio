import argparse
import os
from langchain.vectorstores.chroma import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_community.llms.ollama import Ollama

from get_embedding_function import get_embedding_function

DEFAULT_CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
The answer is based only on the following context:

{context}

---

Question: {question}
Answer:
"""


def main():
    # CLI parser.
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    parser.add_argument(
        "--chroma-dir",
        default=DEFAULT_CHROMA_PATH,
        help="Directory for the Chroma DB (default: chroma).",
    )
    args = parser.parse_args()
    query_text = args.query_text
    query_rag(query_text, args.chroma_dir)


def query_rag(query_text: str, chroma_path: str):
    # Prepare the DB.
    embedding_function = get_embedding_function()
    db = Chroma(persist_directory=chroma_path, embedding_function=embedding_function)

    # Search the DB.
    results = db.similarity_search_with_score(query_text, k=5)

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    # print(prompt)

    model_name = os.getenv("OLLAMA_MODEL", "mistral")
    model = Ollama(model=model_name)
    response_text = model.invoke(prompt)

    sources = [doc.metadata.get("id", None) for doc, _score in results]
    formatted_response = f"Response: {response_text}\nSources: {sources}"
    print(formatted_response)
    return response_text


if __name__ == "__main__":
    main()
