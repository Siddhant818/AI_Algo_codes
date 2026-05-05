# Artificial Recipe Retrieval Report (Agentic RAG)

This project implements a complete RAG-style retrieval and QA pipeline for the recipe dataset from AI Lab Test-4.

## What is included

- Structured dataset in `data/recipes.json`
- Agentic query routing (`max_protein`, `texture_ingredient`, `longest_prep`, `vegetarian_list`, `vegan_option`)
- Retrieval over recipe chunks using TF-IDF + cosine similarity
- Optional OpenAI-backed response generation if `OPENAI_API_KEY` is configured
- CLI to answer all required report queries and optionally save JSON output

## Folder layout

- `data/recipes.json` - recipe records, chef notes, nutrition, queries
- `src/recipe_rag.py` - full retrieval + answering pipeline
- `.env.example` - environment variable template
- `requirements.txt` - Python dependencies

## Setup

1. Open terminal in this folder.
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. (Optional) Configure API key for OpenAI mode:

```powershell
copy .env.example .env
# then edit .env and add your key
```

If no API key is set, the project still runs in local retrieval mode and answers all required queries.

## Run

```powershell
python src/recipe_rag.py --show-context
```

Save answers as JSON:

```powershell
python src/recipe_rag.py --show-context --save-json outputs/answers.json
```

## Expected answers for required queries

1. Highest protein: Chicken Biryani (24 g)
2. Texture ingredient in Paneer Butter Masala: cashew paste
3. Longest preparation time: Chicken Biryani (60 min)
4. Vegetarian recipes: Paneer Butter Masala, Vegetable Lasagna
5. Vegan-modifiable recipe: Miso Ramen (Vegan Optional)
