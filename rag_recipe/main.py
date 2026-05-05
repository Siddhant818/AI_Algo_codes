from indexer import RecipeIndex
from retriever import Retriever
from qa_engine import QAEngine

def main():
    print("=" * 65)
    print("   Agentic RAG — Recipe Retrieval System  |  Test-1B")
    print("=" * 65)

    # ── Step 1: Load & index recipes ──────────────────────────────
    print("\n[1] Loading recipe knowledge base...")
    index = RecipeIndex("data/recipes.json")
    chunks = index.get_chunks()
    print(f"    Indexed {len(chunks)} recipes as text chunks.")

    # ── Step 2: Build retriever ────────────────────────────────────
    retriever = Retriever(chunks)

    # ── Step 3: Init QA engine (Groq API) ─────────────────────────
    print("[2] Connecting to Groq API...")
    qa = QAEngine()
    print("    Connected successfully.\n")

    # ── Step 4: Retrieval queries from the test paper ──────────────
    queries = [
        "Which recipe has the highest protein content?",
        "What ingredient improves texture in Paneer Butter Masala according to chef notes?",
        "Which dish requires the longest preparation time?",
        "Identify all vegetarian recipes from the dataset.",
        "Which recipe can be modified into a vegan option?"
    ]

    print("=" * 65)
    for i, query in enumerate(queries, 1):
        print(f"\nQ{i}: {query}")

        # Retrieve relevant chunks
        retrieved = retriever.search(query, top_k=3)
        print(f"     Retrieved chunks: {[c['name'] for c in retrieved]}")

        # Generate answer via Groq LLM
        answer = qa.answer(query, retrieved)
        print(f"     Answer: {answer}")
        print("-" * 65)

    print("\n[Done] All queries answered via RAG pipeline.")

if __name__ == "__main__":
    main()