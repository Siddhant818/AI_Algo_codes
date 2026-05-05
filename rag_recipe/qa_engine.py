import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

class QAEngine:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found. Check your .env file.")
        self.client = Groq(api_key=api_key)
        self.model = "llama3-8b-8192"   # fast, free-tier Groq model

    def answer(self, query, retrieved_chunks):
        """
        RAG pipeline:
          1. Build context from retrieved chunks
          2. Send (context + query) to Groq LLM
          3. Return the generated answer
        """
        # Step 1 — Build context string from retrieved chunks
        context = "\n\n---\n\n".join(
            [f"[Chunk {i+1}]\n{chunk['text']}"
             for i, chunk in enumerate(retrieved_chunks)]
        )

        # Step 2 — Construct the RAG prompt
        system_prompt = (
            "You are a culinary AI assistant. "
            "Answer the user's question using ONLY the recipe information "
            "provided in the context below. "
            "Be concise, accurate, and cite specific values when available. "
            "Do not make up information outside the context."
        )

        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

        # Step 3 — Call Groq API
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt}
            ],
            temperature=0.2,      # low temp for factual answers
            max_tokens=300
        )

        return response.choices[0].message.content.strip()