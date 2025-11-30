import os
import chromadb
from sentence_transformers import SentenceTransformer
import openai

DB_DIR = "../chroma_db"
COLLECTION_NAME = "cdc_policies"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

openai.api_key = os.environ["OPENAI_API_KEY"]
LLM_MODEL = "gpt-4o-mini"  #check for other models too


# set up Chroma and embedder once
client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_collection(COLLECTION_NAME)
embedder = SentenceTransformer(EMBEDDING_MODEL)


def retrieve_chunks(question, k=4):
    q_vec = embedder.encode([question], convert_to_numpy=True)[0]
    res = collection.query(query_embeddings=[q_vec], n_results=k)
    docs = res["documents"][0]
    return docs


def answer_vanilla(question: str) -> str:
    """
    System 1: plain LLM, no documents.
    """
    system_text = (
        "You are a helpful assistant who answers questions about CDC health guidelines. "
        "Use your general knowledge to answer."
    )
    reply = openai.ChatCompletion.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_text},
            {"role": "user", "content": question},
        ],
        temperature=0.7,
    )
    return reply["choices"][0]["message"]["content"].strip()


def answer_rag(question: str) -> str:
    """
    System 2: RAG – we fetch chunks, then ask the LLM to only use them.
    """
    ctx_chunks = retrieve_chunks(question, k=4)
    context_text = "\n\n---\n\n".join(ctx_chunks)

    system_text = (
        "You are the Policy Navigator. You must only use the information given "
        "in the CONTEXT below. If the answer is not clearly in the context, "
        "reply exactly with: 'The required information is not available in my current resource database.'"
    )

    user_prompt = f"""
CONTEXT:
{context_text}

QUESTION:
{question}
"""

    reply = openai.ChatCompletion.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    return reply["choices"][0]["message"]["content"].strip()


if __name__ == "__main__":
    q = "What does the CDC say about COVID-19 boosters for older adults?"
    print("Vanilla:\n", answer_vanilla(q))
    print("\nRAG:\n", answer_rag(q))
