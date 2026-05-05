from groq import Groq
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from pypdf import PdfReader
from config import GROQ_API_KEY

# -------------------------
# LOAD PDF
# -------------------------

PDF_PATH = "data/Crime_Agent_Test.pdf"

def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for p in reader.pages:
        if p.extract_text():
            text += p.extract_text() + "\n"
    return text

# -------------------------
# CHUNKING
# -------------------------

def chunk_text(text, size=400):
    words = text.split()
    chunks = []
    for i in range(0, len(words), size):
        chunks.append(" ".join(words[i:i+size]))
    return chunks

# -------------------------
# BUILD VECTOR DB
# -------------------------

print("Loading PDF...")
doc = load_pdf(PDF_PATH)

print("Chunking...")
chunks = chunk_text(doc)

print("Embedding...")
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(chunks)

dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(np.array(embeddings))

# -------------------------
# GROQ LLM
# -------------------------

client = Groq(api_key=GROQ_API_KEY)

def ask(query, k=3):
    q_emb = model.encode([query])
    D, I = index.search(np.array(q_emb), k)
    
    context = "\n\n".join([chunks[i] for i in I[0]])
    
    prompt = f"""
You are a crime investigation assistant.
Answer ONLY using the context.

Context:
{context}

Question: {query}
"""
    
    resp = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role":"user","content":prompt}]
)
    
    return resp.choices[0].message.content

# -------------------------
# TEST QUERIES
# -------------------------

if __name__ == "__main__":
    questions = [
        "What distinguishing physical features were reported by witnesses?",
        "What is the connection between Sophia Reynolds and the crime scene?",
        "What ballistic evidence was recovered from the abandoned vehicle?",
        "How much of the stolen property remains unrecovered?",
        "What international coordination has been initiated regarding this case?"
    ]
    
    for q in questions:
        print("\nQ:", q)
        print("A:", ask(q))