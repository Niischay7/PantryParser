import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
"""# Q1: Recipe Scraping, NER Ingredient Extraction, and Recipe–Ingredient Mapping

- **(a)** Scrape 10,000 recipes and save the raw dataset.
- **(b)** Train a Named Entity Recognition model on this recipe dataset and use it to extract
  ingredient names from the raw ingredient phrases.
- **(c)** Store the result as a (Recipe ID)–(Ingredient Name) mapping, and export a
  human-readable sample of 100 randomly chosen recipes."""
))

cells.append(nbf.v4.new_markdown_cell(
"""## Q1(a): Scraping 10,000 recipes

**Source:** [food.com](https://www.food.com).

**Method:**
1. food.com publishes an XML sitemap (`sitemap-1.xml.gz`) listing recipe page URLs.
2. Each recipe page embeds a `schema.org/Recipe` JSON-LD block inside a
   `<script type="application/ld+json">` tag. `BeautifulSoup` parses the page HTML to locate that
   script tag, then the JSON payload is parsed to pull out title, ingredient phrases, instructions,
   prep/cook/total time, servings, category, cuisine, and rating info.
3. Requests are issued concurrently (a thread pool, rate-limited with small random delays and
   retry/backoff on failures) and results are written to CSV incrementally.

The full scraping logic lives in [`scripts/scraper_lib.py`](../scripts/scraper_lib.py) and was run
to completion to produce `data/raw/recipes_raw.csv` (a full 10,000-page crawl takes on the order of
an hour, so it was run once as a background job rather than re-run on every notebook execution)."""
))

cells.append(nbf.v4.new_code_cell(
"""import sys
sys.path.insert(0, "../scripts")
from scraper_lib import get_recipe_urls, parse_recipe_html, fetch_one, CSV_FIELDS
import inspect

print(inspect.getsource(parse_recipe_html))"""
))

cells.append(nbf.v4.new_markdown_cell(
"""### Demo: scrape a handful of recipes live

To demonstrate the pipeline actually works end-to-end, we fetch and parse a small number of
recipes here."""
))

cells.append(nbf.v4.new_code_cell(
"""import requests
import pandas as pd

demo_urls = get_recipe_urls(limit=5)
session = requests.Session()
demo_records = [fetch_one(u, session) for u in demo_urls]
demo_records = [r for r in demo_records if r]

pd.DataFrame(demo_records)[["recipe_id", "title", "num_ingredients", "num_steps", "servings"]]"""
))

cells.append(nbf.v4.new_markdown_cell(
"""### Full raw dataset (10,000 recipes)

This CSV is the raw-data deliverable for Q1(a): one row per recipe, with the raw ingredient
phrases and instructions exactly as they appeared on the page."""
))

cells.append(nbf.v4.new_code_cell(
"""raw_df = pd.read_csv("../data/raw/recipes_raw.csv")
print(f"Total recipes scraped: {len(raw_df)}")
print(f"Columns: {list(raw_df.columns)}")
raw_df.head(5)"""
))

cells.append(nbf.v4.new_code_cell(
"""assert raw_df["recipe_id"].is_unique
print("Sample raw ingredients field:")
print(raw_df.iloc[0]["ingredients_raw"])
print()
print("Sample raw instructions field:")
print(raw_df.iloc[0]["instructions_raw"][:400], "...")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## Q1(b): NER extraction of ingredient names

Every recipe first gets a randomly assigned Recipe ID (`recipe_id` below, independent of the
site's own URL-based id, which is kept as `source_recipe_id` for traceability).

**NER approach (trained on this dataset, not just an off-the-shelf pretrained model):**
1. We generate *silver labels* for a sample of ingredient phrases from this dataset by running
   `ingredient_parser_nlp` (a pretrained CRF ingredient-tagging model) and locating the character
   span of its predicted `NAME` entity inside the original phrase text.
2. We use those (phrase, entity-span) pairs to **train a spaCy NER model from scratch on this
   recipe dataset**, with a single `INGREDIENT` entity label.
3. We evaluate the trained model on a held-out dev split, then use **our own trained model**
   (not the pretrained parser) to extract ingredient names for all 10,000 recipes."""
))

cells.append(nbf.v4.new_code_cell(
"""import numpy as np
import random
import re
import os

rng = np.random.default_rng(42)
random_ids = rng.permutation(np.arange(1, len(raw_df) + 1))

raw_df = raw_df.rename(columns={"recipe_id": "source_recipe_id"})
raw_df["recipe_id"] = random_ids

os.makedirs("../data/processed", exist_ok=True)
ID_MAP_CSV = "../data/processed/Q1_recipe_id_map.csv"
raw_df[["recipe_id", "source_recipe_id", "title", "url"]].to_csv(ID_MAP_CSV, index=False)
print(f"Saved random Recipe ID map ({len(raw_df)} recipes) to {ID_MAP_CSV}")
raw_df[["recipe_id", "source_recipe_id", "title", "url"]].head(5)"""
))

cells.append(nbf.v4.new_code_cell(
"""recipe_phrases = []
for _, row in raw_df.iterrows():
    rid = row["recipe_id"]
    phrases = str(row["ingredients_raw"]).split(" | ")
    seen = set()
    for phrase in phrases:
        phrase = phrase.strip()
        if phrase and phrase not in seen:
            seen.add(phrase)
            recipe_phrases.append((rid, phrase))

unique_phrases = sorted({phrase for _, phrase in recipe_phrases})
print(f"{len(recipe_phrases)} (recipe_id, phrase) pairs across {raw_df['recipe_id'].nunique()} recipes")
print(f"{len(unique_phrases)} distinct ingredient phrases")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""### Silver-label a training sample using the pretrained parser"""
))

cells.append(nbf.v4.new_code_cell(
"""from ingredient_parser import parse_ingredient

random.seed(42)
TRAIN_POOL_SIZE = 8000
sample_phrases = random.sample(unique_phrases, min(TRAIN_POOL_SIZE, len(unique_phrases)))

def find_name_span(phrase):
    try:
        parsed = parse_ingredient(phrase)
    except Exception:
        return None
    if not parsed.name:
        return None
    name_parts = sorted(parsed.name, key=lambda n: n.starting_index)
    name_text = " ".join(p.text for p in name_parts).strip()
    if not name_text:
        return None
    idx = phrase.lower().find(name_text.lower())
    if idx == -1:
        return None
    return (idx, idx + len(name_text))

silver_examples = []
for phrase in sample_phrases:
    span = find_name_span(phrase)
    if span is None:
        continue
    start, end = span
    silver_examples.append((phrase, {"entities": [(start, end, "INGREDIENT")]}))

print(f"Built {len(silver_examples)} silver-labeled training examples from {len(sample_phrases)} sampled phrases")
silver_examples[:5]"""
))

cells.append(nbf.v4.new_code_cell(
"""random.shuffle(silver_examples)
n_dev = max(1, int(0.1 * len(silver_examples)))
dev_examples = silver_examples[:n_dev]
train_examples_raw = silver_examples[n_dev:]
print(f"Train examples: {len(train_examples_raw)}, dev examples: {len(dev_examples)}")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""### Train a spaCy NER model on the silver-labeled training examples"""
))

cells.append(nbf.v4.new_code_cell(
"""import spacy
from spacy.training import Example
from spacy.util import fix_random_seed

fix_random_seed(42)
nlp = spacy.blank("en")
ner = nlp.add_pipe("ner")
ner.add_label("INGREDIENT")

train_examples = []
for text, ann in train_examples_raw:
    doc = nlp.make_doc(text)
    train_examples.append(Example.from_dict(doc, ann))

N_EPOCHS = 20
optimizer = nlp.initialize(lambda: train_examples)
for epoch in range(N_EPOCHS):
    random.shuffle(train_examples)
    losses = {}
    for batch in spacy.util.minibatch(train_examples, size=16):
        nlp.update(batch, drop=0.2, losses=losses, sgd=optimizer)
    print(f"epoch {epoch + 1}/{N_EPOCHS} - ner loss: {losses['ner']:.2f}")"""
))

cells.append(nbf.v4.new_code_cell(
"""def predict_name(nlp_model, text):
    doc = nlp_model(text)
    ents = [e for e in doc.ents if e.label_ == "INGREDIENT"]
    if not ents:
        return None
    return max(ents, key=lambda e: len(e.text)).text

correct = 0
for text, ann in dev_examples:
    start, end = ann["entities"][0][0], ann["entities"][0][1]
    gold_text = text[start:end].strip().lower()
    pred_text = predict_name(nlp, text)
    if pred_text and pred_text.strip().lower() == gold_text:
        correct += 1

accuracy = correct / len(dev_examples) if dev_examples else 0.0
print(f"Dev-set exact-match accuracy: {accuracy:.2%} ({correct}/{len(dev_examples)})")

MODEL_DIR = "../models/ingredient_ner_spacy"
os.makedirs("../models", exist_ok=True)
nlp.to_disk(MODEL_DIR)
print(f"Saved trained NER model to {MODEL_DIR}")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""### Apply the trained model to all 10,000 recipes"""
))

cells.append(nbf.v4.new_code_cell(
"""def clean_name(text):
    if not text:
        return None
    text = text.strip().lower()
    text = re.sub(r"\\s+", " ", text)
    text = text.strip(" .,;:-")
    return text if text else None

phrases_only = [phrase for _, phrase in recipe_phrases]
docs = nlp.pipe(phrases_only, batch_size=256)

records = []
for (rid, phrase), doc in zip(recipe_phrases, docs):
    ents = [e for e in doc.ents if e.label_ == "INGREDIENT"]
    name = clean_name(max(ents, key=lambda e: len(e.text)).text) if ents else None
    records.append({"recipe_id": rid, "ingredient_phrase": phrase, "ingredient_name": name})

parsed_df = pd.DataFrame(records)
n_before = len(parsed_df)
parsed_df = parsed_df.dropna(subset=["ingredient_name"])
parsed_df = parsed_df[parsed_df["ingredient_name"].str.len() > 0]
parsed_df = parsed_df.drop_duplicates(subset=["recipe_id", "ingredient_phrase"])
print(f"Extracted ingredient names for {len(parsed_df)}/{n_before} phrases using the trained NER model")

OUT_CSV = "../data/processed/Q1b_ingredients_parsed.csv"
parsed_df.to_csv(OUT_CSV, index=False)
print(f"Saved to {OUT_CSV}")
parsed_df.sample(10, random_state=1)"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## Q1(c): Store recipes as (Recipe ID) — (Ingredient Name)

Build a clean bipartite mapping table from the NER output of Q1(b): one row per distinct
`(recipe_id, ingredient_name)` pair. We then randomly pick 100 Recipe IDs and write out their
full `(Recipe ID)-(Ingredient Name)` information to a human-readable text file."""
))

cells.append(nbf.v4.new_code_cell(
"""PARSED_CSV = "../data/processed/Q1b_ingredients_parsed.csv"
ID_MAP_CSV = "../data/processed/Q1_recipe_id_map.csv"
OUT_CSV = "../data/processed/Q1c_recipe_ingredient_mapping.csv"
OUT_TXT = "../results/Q1c_sample_100_recipes.txt"

parsed_df = pd.read_csv(PARSED_CSV)
id_map = pd.read_csv(ID_MAP_CSV)[["recipe_id", "title", "url"]].set_index("recipe_id")
print(f"Loaded {len(parsed_df)} parsed ingredient rows")

mapping_df = parsed_df[["recipe_id", "ingredient_name"]].drop_duplicates()
mapping_df = mapping_df.sort_values(["recipe_id", "ingredient_name"]).reset_index(drop=True)

print(f"{len(mapping_df)} unique (Recipe ID, Ingredient Name) rows across "
      f"{mapping_df['recipe_id'].nunique()} recipes")
mapping_df.head(15)"""
))

cells.append(nbf.v4.new_code_cell(
"""os.makedirs("../data/processed", exist_ok=True)
mapping_df.to_csv(OUT_CSV, index=False)
print(f"Saved full (Recipe ID, Ingredient Name) mapping to {OUT_CSV}")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""### Random sample of 100 recipes as a text file

For each of the 100 randomly chosen Recipe IDs, list the recipe's title/URL and raw ingredient
phrases (as scraped), followed by the `Recipe ID - Ingredient Name` table produced by the trained
NER model, e.g.:

```
Ingredients for Recipe 'Egyptian-lentil-soup' (http://allrecipes.com/recipe/222661/egyptian-lentil-soup/)
3 cups water
1 cup red lentils
1 roma tomato, quartered

Recipe ID   Ingredient Name
1           water
1           Red lentils
1           Roma tomato
```"""
))

cells.append(nbf.v4.new_code_cell(
'''rng = np.random.default_rng(7)
all_ids = mapping_df["recipe_id"].unique()
sample_ids = sorted(rng.choice(all_ids, size=100, replace=False).tolist())

os.makedirs("../results", exist_ok=True)
lines = []
for rid in sample_ids:
    title = id_map.loc[rid, "title"]
    url = id_map.loc[rid, "url"]
    lines.append(f"Ingredients for Recipe {title!r} ({url})")

    phrases = parsed_df.loc[parsed_df["recipe_id"] == rid, "ingredient_phrase"].tolist()
    for phrase in phrases:
        lines.append(phrase)
    lines.append("")

    lines.append(f"{\'Recipe ID\':<12}{\'Ingredient Name\'}")
    names = mapping_df.loc[mapping_df["recipe_id"] == rid, "ingredient_name"].tolist()
    for name in names:
        lines.append(f"{rid:<12}{name}")
    lines.append("")
    lines.append("=" * 60)
    lines.append("")

with open(OUT_TXT, "w") as f:
    f.write("\\n".join(lines))

print(f"Saved (Recipe ID)-(Ingredient Name) info for {len(sample_ids)} randomly "
      f"chosen recipes to {OUT_TXT}")'''
))

nb["cells"] = cells
with open("notebooks/Q1.ipynb", "w") as f:
    nbf.write(nb, f)
print("wrote notebooks/Q1.ipynb")
