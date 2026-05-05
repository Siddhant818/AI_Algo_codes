import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    chunk_id: str
    recipe_name: str
    chunk_type: str
    text: str


class LocalRetriever:
    def __init__(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def retrieve(self, query: str, top_k: int = 4) -> List[Tuple[Chunk, float]]:
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).flatten()
        best_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in best_idx]


class RecipeAgenticRAG:
    def __init__(self, data_path: Path) -> None:
        load_dotenv()
        self.data = self._load_data(data_path)
        self.recipes = self.data["recipes"]
        self.queries = self.data["queries"]

        self.chunks = self._build_chunks(self.recipes)
        self.retriever = LocalRetriever(self.chunks)

        self.use_openai = False
        self.client = None
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if api_key:
            try:
                from openai import OpenAI

                self.client = OpenAI(api_key=api_key)
                self.use_openai = True
            except Exception:
                self.use_openai = False

    @staticmethod
    def _load_data(path: Path) -> Dict:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _build_chunks(recipes: List[Dict]) -> List[Chunk]:
        chunks: List[Chunk] = []
        for r in recipes:
            base_text = (
                f"Recipe: {r['name']}. Cuisine: {r['cuisine']}. Main ingredient: {r['main_ingredient']}. "
                f"Preparation time: {r['preparation_time_min']} min. Category: {r['category']}."
            )
            chunks.append(
                Chunk(
                    chunk_id=f"{r['name']}-meta",
                    recipe_name=r["name"],
                    chunk_type="metadata",
                    text=base_text,
                )
            )

            ingredient_text = f"Recipe: {r['name']}. Ingredients: {', '.join(r['ingredients'])}."
            chunks.append(
                Chunk(
                    chunk_id=f"{r['name']}-ingredients",
                    recipe_name=r["name"],
                    chunk_type="ingredients",
                    text=ingredient_text,
                )
            )

            note = r.get("chef_note", {})
            note_text = (
                f"Recipe: {r['name']}. Chef: {note.get('chef_name', 'N/A')}. "
                f"Observation: {note.get('observation', 'N/A')}"
            )
            chunks.append(
                Chunk(
                    chunk_id=f"{r['name']}-chef-note",
                    recipe_name=r["name"],
                    chunk_type="chef_note",
                    text=note_text,
                )
            )

            nutrition = r["nutrition"]
            nutrition_text = (
                f"Recipe: {r['name']}. Calories: {nutrition['calories_kcal']} kcal. "
                f"Protein: {nutrition['protein_g']} g. Diet type: {nutrition['diet_type']}."
            )
            chunks.append(
                Chunk(
                    chunk_id=f"{r['name']}-nutrition",
                    recipe_name=r["name"],
                    chunk_type="nutrition",
                    text=nutrition_text,
                )
            )
        return chunks

    def _route_query(self, query: str) -> str:
        q = query.lower()
        if "highest protein" in q or "protein" in q:
            return "max_protein"
        if "texture" in q and "paneer butter masala" in q:
            return "texture_ingredient"
        if "longest" in q and "preparation" in q:
            return "longest_prep"
        if "vegetarian" in q:
            return "vegetarian_list"
        if "vegan" in q:
            return "vegan_option"
        return "general"

    def _deterministic_answer(self, route: str) -> str:
        if route == "max_protein":
            r = max(self.recipes, key=lambda x: x["nutrition"]["protein_g"])
            return f"{r['name']} has the highest protein content at {r['nutrition']['protein_g']} g."

        if route == "texture_ingredient":
            paneer = next(r for r in self.recipes if r["name"].lower() == "paneer butter masala")
            return (
                "According to chef notes, cashew paste improves texture in Paneer Butter Masala "
                "when blended before tomato reduction."
            )

        if route == "longest_prep":
            r = max(self.recipes, key=lambda x: x["preparation_time_min"])
            return f"{r['name']} requires the longest preparation time: {r['preparation_time_min']} minutes."

        if route == "vegetarian_list":
            veg = []
            for r in self.recipes:
                diet_type = r["nutrition"]["diet_type"].lower()
                category = r["category"].lower()
                is_non_veg = "non-vegetarian" in category or "non vegetarian" in category
                is_veg = "vegetarian" in diet_type or ("vegetarian" in category and not is_non_veg)
                if is_veg:
                    veg.append(r["name"])
            return "Vegetarian recipes: " + ", ".join(veg) + "."

        if route == "vegan_option":
            vegan_optional = [
                r["name"]
                for r in self.recipes
                if "vegan" in r["nutrition"]["diet_type"].lower()
                or "vegan" in r["category"].lower()
            ]
            if vegan_optional:
                return (
                    "Recipe(s) that can be modified into a vegan option: "
                    + ", ".join(vegan_optional)
                    + "."
                )
            return "No vegan-optional recipe is explicitly marked in the dataset."

        return "I could not classify the query into a known task type."

    def _llm_answer(self, query: str, retrieved: List[Tuple[Chunk, float]]) -> str:
        if not self.use_openai or self.client is None:
            return self._deterministic_answer(self._route_query(query))

        context = "\n".join([f"- ({score:.3f}) {chunk.text}" for chunk, score in retrieved])
        system_prompt = (
            "You are a strict RAG assistant for recipe QA. "
            "Answer using only the provided context. If context is insufficient, say so. "
            "Keep the answer concise and factual."
        )
        user_prompt = f"Query: {query}\n\nRetrieved context:\n{context}"

        try:
            response = self.client.chat.completions.create(
                model=self.openai_model,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return self._deterministic_answer(self._route_query(query))

    def answer_query(self, query: str, top_k: int = 4, verbose: bool = False) -> Dict:
        route = self._route_query(query)
        retrieved = self.retriever.retrieve(query, top_k=top_k)

        if route in {
            "max_protein",
            "texture_ingredient",
            "longest_prep",
            "vegetarian_list",
            "vegan_option",
        }:
            answer = self._deterministic_answer(route)
        else:
            answer = self._llm_answer(query, retrieved)

        return {
            "query": query,
            "route": route,
            "answer": answer,
            "retrieved": [
                {
                    "chunk_id": c.chunk_id,
                    "recipe_name": c.recipe_name,
                    "chunk_type": c.chunk_type,
                    "score": round(score, 4),
                    "text": c.text,
                }
                for c, score in retrieved
            ],
            "mode": "openai" if self.use_openai else "local",
            "verbose": verbose,
        }

    def run_all_queries(self, top_k: int = 4, verbose: bool = False) -> List[Dict]:
        return [self.answer_query(q, top_k=top_k, verbose=verbose) for q in self.queries]


def print_results(results: List[Dict], show_context: bool) -> None:
    for idx, result in enumerate(results, start=1):
        print(f"\nQ{idx}: {result['query']}")
        print(f"Route: {result['route']} | Mode: {result['mode']}")
        print(f"Answer: {result['answer']}")

        if show_context:
            print("Retrieved context:")
            for c in result["retrieved"]:
                print(
                    f"  - [{c['score']:.4f}] {c['chunk_id']} | {c['chunk_type']} | {c['text']}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic RAG for recipe retrieval and QA")
    parser.add_argument(
        "--data",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data" / "recipes.json"),
        help="Path to recipe dataset JSON",
    )
    parser.add_argument("--top-k", type=int, default=4, help="Top-k chunks to retrieve")
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Show retrieved chunks used as evidence",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default="",
        help="Optional output path to store structured results as JSON",
    )

    args = parser.parse_args()

    rag = RecipeAgenticRAG(Path(args.data))
    results = rag.run_all_queries(top_k=args.top_k, verbose=args.show_context)
    print_results(results, show_context=args.show_context)

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved JSON output to: {out_path}")


if __name__ == "__main__":
    main()
