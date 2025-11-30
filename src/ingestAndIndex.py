import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

DATA_DIR = "/Users/pranayinisingh/Desktop/Fall 2025/Gen AI/policyNav/data"
DB_DIR = "/Users/pranayinisingh/Desktop/Fall 2025/Gen AI/policyNav/chroma_db"
COLLECTION_NAME = "cdc_policies"

# small, fast embedding model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def load_pdfs(folder):
    docs = []
    for name in os.listdir(folder):
        if name.lower().endswith(".pdf"):
            path = os.path.join(folder, name)
            reader = PdfReader(path)
            text = ""
            for page in reader.pages:
                t = page.extract_text() or ""
                text += t + "\n"
            docs.append({"id": name, "text": text})
    return docs


# -------- chunking strategy 1: fixed size + overlap --------
def chunk_fixed(text, size=500, overlap=100):
    chunks = []
    i = 0
    while i < len(text):
        part = text[i:i + size]
        part = part.strip()
        if part:
            chunks.append(part)
        i += size - overlap
    return chunks


# -------- chunking strategy 2: paragraph-ish --------
def chunk_paragraph(text, max_len=500):
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    cur = ""
    for p in paras:
        if len(cur) + len(p) + 1 <= max_len:
            if cur:
                cur += "\n" + p
            else:
                cur = p
        else:
            if cur:
                chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


def main():
    docs = load_pdfs(DATA_DIR)
    print("Loaded", len(docs), "PDFs")

    # choose which chunking you want to use here
    use_strategy = "paragraph"   # or "fixed"

    if use_strategy == "fixed":
        chunk_fn = chunk_fixed
    else:
        chunk_fn = chunk_paragraph

    model = SentenceTransformer(EMBEDDING_MODEL)

    client = chromadb.PersistentClient(path=DB_DIR)

    # keep it simple: try to delete old collection if it exists
    try:
        client.delete_collection(COLLECTION_NAME)
    except:
        pass

    col = client.get_or_create_collection(COLLECTION_NAME)

    all_texts = []
    all_ids = []
    all_meta = []

    for doc in docs:
        pieces = chunk_fn(doc["text"])
        for i, c in enumerate(pieces):
            all_texts.append(c)
            all_ids.append(f"{doc['id']}_chunk_{i}")
            all_meta.append({"source": doc["id"], "i": i})

    print("Total chunks:", len(all_texts))

    embs = model.encode(all_texts, convert_to_numpy=True)

    col.add(
        ids=all_ids,
        documents=all_texts,
        metadatas=all_meta,
        embeddings=embs
    )
    print("Done building index using", use_strategy, "chunking.")


if __name__ == "__main__":
    main()
