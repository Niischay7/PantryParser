# PantryParser

### Recipe Scraping & Ingredient NER Pipeline

End-to-end pipeline that **scrapes 10,000 recipes from food.com**, trains a custom **spaCy Named-Entity-Recognition model** to pull clean ingredient names out of messy ingredient phrases, and analyses the resulting cuisine (ingredient frequencies, recipe-size distribution and the Zipf-like frequency–rank law).

> Course project: Computational Gastronomy (CGAS), Assignment 1 (Group 54).

## Highlights

| | |
|---|---|
| Recipes scraped | **10,000** (food.com, schema.org JSON-LD) |
| Ingredient phrases | 91,706 (40,827 distinct) |
| NER dev-set exact-match accuracy | **91.8 %** (705 / 768) |
| Unique ingredients found | **7,337** |
| Average recipe size | **8.61** ingredients (median 8, range 1–30) |
| Most common ingredients | salt, butter, sugar, garlic, eggs, onion, flour, water |

## How it works

1. **Scraping (`scripts/scraper_lib.py`).** Recipe URLs come from food.com's XML sitemap. Each page's `schema.org/Recipe` JSON-LD block is parsed with BeautifulSoup to get title, ingredients, instructions, times, servings, cuisine and ratings. Requests run in a rate-limited thread pool with retry/backoff, and rows are written to CSV as they arrive.
2. **Silver labelling.** 8,000 sampled ingredient phrases are tagged with the pretrained `ingredient_parser_nlp` CRF. The character span of its `NAME` entity becomes a training label (7,688 usable examples).
3. **Custom NER.** A blank spaCy English pipeline with an `INGREDIENT` entity is trained for 20 epochs on these silver labels (90/10 train/dev split). The model is saved in `models/ingredient_ner_spacy/`.
4. **Extraction and mapping.** The trained model runs on all 91,706 phrases. Names are normalised and stored as a `(recipe_id, ingredient_name)` bipartite table with 86,084 rows.
5. **Analysis.** Ingredient frequencies, recipe-size distribution and CDF, and a log-log frequency–rank plot.

## Results

### Recipe size distribution
![Recipe size distribution](results/Q2b_recipe_size_distribution.png)

### Cumulative distribution of recipe size
![CDF of recipe size](results/Q2c_cumulative_distribution.png)

### Frequency–rank distribution (log-log)
A small number of ingredients (salt, butter, sugar…) appear in a large share of recipes, and usage falls off in a heavy-tailed, Zipf-like curve.

![Frequency-rank](results/Q3a_frequency_rank_distribution.png)

## Repository layout

```
notebooks/   Q1 (scrape + NER + mapping), Q2 (frequencies, size dist., CDF), Q3 (frequency-rank)
scripts/     scraper_lib.py (scraper) and make_q*.py (notebook generators)
models/      trained spaCy ingredient NER model
data/raw/        recipes_raw.csv (10k scraped recipes), scrape.log
data/processed/  recipe-id map, parsed ingredients, (recipe_id, ingredient) mapping
results/     plots, ingredient frequency table, 100-recipe sample
```

## Running it

```bash
pip install requests beautifulsoup4 lxml pandas numpy matplotlib spacy ingredient-parser-nlp jupyter
jupyter notebook notebooks/Q1.ipynb   # then Q2, Q3
```

The scraped dataset is already in `data/raw/`, so Q2 and Q3 run without scraping again.

**Tech:** Python · requests · BeautifulSoup · spaCy · pandas · matplotlib
