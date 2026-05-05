import json

class RecipeIndex:
    def __init__(self, data_path="data/recipes.json"):
        with open(data_path, "r") as f:
            self.recipes = json.load(f)

    def get_all(self):
        return self.recipes

    def get_chunks(self):
        """
        Convert each recipe into a plain-text chunk for retrieval.
        Each chunk contains all relevant fields in readable form.
        """
        chunks = []
        for r in self.recipes:
            text = (
                f"Recipe Name: {r['name']}\n"
                f"Cuisine: {r['cuisine']}\n"
                f"Main Ingredient: {r['main_ingredient']}\n"
                f"Preparation Time: {r['prep_time_min']} minutes\n"
                f"Category: {r['category']}\n"
                f"Ingredients: {', '.join(r['ingredients'])}\n"
                f"Calories: {r['calories']} kcal\n"
                f"Protein: {r['protein_g']}g\n"
                f"Diet Type: {r['diet_type']}\n"
                f"Chef Note: {r['chef_note'] if r['chef_note'] else 'N/A'}\n"
                f"Chef: {r['chef'] if r['chef'] else 'N/A'}"
            )
            chunks.append({
                "id": r["id"],
                "name": r["name"],
                "text": text,
                "data": r
            })
        return chunks