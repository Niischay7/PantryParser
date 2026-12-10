import csv
import gzip
import io
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from bs4 import BeautifulSoup

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.0 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/119.0 Safari/537.36",
]

SITEMAP_URL = "https://www.food.com/sitemap-1.xml.gz"

CSV_FIELDS = [
    "recipe_id",
    "url",
    "title",
    "description",
    "ingredients_raw",
    "num_ingredients",
    "instructions_raw",
    "num_steps",
    "prep_time",
    "cook_time",
    "total_time",
    "servings",
    "category",
    "cuisine",
    "keywords",
    "date_published",
    "rating_value",
    "rating_count",
]

_write_lock = threading.Lock()


def get_recipe_urls(sitemap_url=SITEMAP_URL, limit=None):
    resp = requests.get(sitemap_url, headers={"User-Agent": random.choice(USER_AGENTS)}, timeout=30)
    resp.raise_for_status()
    xml_bytes = gzip.decompress(resp.content) if sitemap_url.endswith(".gz") else resp.content
    soup = BeautifulSoup(xml_bytes, "xml")
    urls = [loc.text.strip() for loc in soup.find_all("loc")]
    urls = [u for u in urls if "/recipe/" in u]
    if limit:
        urls = urls[:limit]
    return urls


def _extract_recipe_id(url):
    m = re.search(r"-(\d+)/?$", url)
    return int(m.group(1)) if m else None


def _flatten_instructions(instr):
    steps = []
    if instr is None:
        return steps
    if isinstance(instr, str):
        return [instr.strip()]
    if isinstance(instr, dict):
        instr = [instr]
    for item in instr:
        if isinstance(item, str):
            steps.append(item.strip())
        elif isinstance(item, dict):
            if item.get("@type") == "HowToSection" and "itemListElement" in item:
                for sub in item["itemListElement"]:
                    if isinstance(sub, dict) and sub.get("text"):
                        steps.append(sub["text"].strip())
            elif item.get("text"):
                steps.append(item["text"].strip())
    return steps


def parse_recipe_html(html, url):
    soup = BeautifulSoup(html, "lxml")
    for script in soup.find_all("script", type="application/ld+json"):
        if not script.string:
            continue
        try:
            data = json.loads(script.string)
        except (json.JSONDecodeError, TypeError):
            continue
        items = data if isinstance(data, list) else [data]
        expanded = []
        for it in items:
            if isinstance(it, dict) and "@graph" in it:
                expanded.extend(it["@graph"])
            else:
                expanded.append(it)
        for item in expanded:
            if not isinstance(item, dict):
                continue
            item_type = item.get("@type")
            is_recipe = item_type == "Recipe" or (isinstance(item_type, list) and "Recipe" in item_type)
            if not is_recipe:
                continue

            ingredients = item.get("recipeIngredient") or item.get("ingredients") or []
            ingredients = [i.strip() for i in ingredients if isinstance(i, str) and i.strip()]
            steps = _flatten_instructions(item.get("recipeInstructions"))

            rating = item.get("aggregateRating") or {}
            if not isinstance(rating, dict):
                rating = {}

            return {
                "recipe_id": _extract_recipe_id(url),
                "url": url,
                "title": (item.get("name") or "").strip(),
                "description": (item.get("description") or "").strip(),
                "ingredients_raw": " | ".join(ingredients),
                "num_ingredients": len(ingredients),
                "instructions_raw": " || ".join(steps),
                "num_steps": len(steps),
                "prep_time": item.get("prepTime"),
                "cook_time": item.get("cookTime"),
                "total_time": item.get("totalTime"),
                "servings": item.get("recipeYield"),
                "category": item.get("recipeCategory"),
                "cuisine": item.get("recipeCuisine"),
                "keywords": item.get("keywords"),
                "date_published": item.get("datePublished"),
                "rating_value": rating.get("ratingValue"),
                "rating_count": rating.get("ratingCount"),
            }
    return None


def fetch_one(url, session, max_retries=3):
    for attempt in range(max_retries):
        try:
            resp = session.get(url, headers={"User-Agent": random.choice(USER_AGENTS)}, timeout=20)
            if resp.status_code == 200:
                record = parse_recipe_html(resp.text, url)
                if record and record["title"] and record["num_ingredients"] > 0:
                    return record
                return None
            if resp.status_code in (429, 503):
                time.sleep(2 ** attempt + random.random())
                continue
            return None
        except requests.RequestException:
            time.sleep(1 + random.random())
    return None


def load_done_ids(csv_path):
    done = set()
    if Path(csv_path).exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add(row["url"])
    return done


def scrape_recipes(target_count, csv_path, log_path, max_workers=12, url_limit=None):
    csv_path = Path(csv_path)
    log_path = Path(log_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    already_done = load_done_ids(csv_path)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0

    def log(msg):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log("Fetching sitemap URL list...")
    all_urls = get_recipe_urls(limit=url_limit)
    urls = [u for u in all_urls if u not in already_done]
    log(f"Sitemap has {len(all_urls)} URLs; {len(already_done)} already scraped; {len(urls)} remaining to try.")

    success = len(already_done)
    fail = 0
    session = requests.Session()

    csv_file = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
    if write_header:
        writer.writeheader()
        csv_file.flush()

    def worker(url):
        time.sleep(random.uniform(0.05, 0.25))
        return url, fetch_one(url, session)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        url_iter = iter(urls)

        def submit_next():
            try:
                u = next(url_iter)
                futures[executor.submit(worker, u)] = u
            except StopIteration:
                pass

        for _ in range(min(max_workers * 4, len(urls))):
            submit_next()

        while futures and success < target_count:
            for fut in as_completed(list(futures.keys()), timeout=None):
                del futures[fut]
                url, record = fut.result()
                if record:
                    with _write_lock:
                        writer.writerow(record)
                        csv_file.flush()
                    success += 1
                else:
                    fail += 1
                if success % 250 == 0 and record:
                    log(f"progress: {success} scraped / {fail} failed / target {target_count}")
                submit_next()
                if success >= target_count:
                    break

    csv_file.close()
    log(f"DONE. success={success} fail={fail}")
    return success, fail
