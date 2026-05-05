class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def _score(self, query, chunk_text):
        """
        Simple TF-style keyword scoring — no external libraries needed.
        Counts how many unique query words appear in the chunk.
        """
        query_words = set(query.lower().split())
        # Remove common stop words so they don't inflate scores
        stop_words = {"which", "what", "who", "the", "is", "are",
                      "a", "an", "of", "in", "to", "from", "can",
                      "be", "into", "according", "all", "does", "has"}
        query_words -= stop_words
        chunk_lower = chunk_text.lower()
        return sum(1 for w in query_words if w in chunk_lower)

    def search(self, query, top_k=3):
        """Return top_k most relevant chunks for the query."""
        scored = [
            (self._score(query, chunk["text"]), chunk)
            for chunk in self.chunks
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        # Return top_k chunks that have at least 1 matching word
        results = [chunk for score, chunk in scored[:top_k] if score > 0]
        # If nothing matched, return all chunks as fallback context
        return results if results else [c for _, c in scored[:top_k]]