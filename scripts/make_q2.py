import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
"""# Q2: Ingredient Frequencies, Recipe Size Distribution, and CDF

- **(a)** Number of unique ingredients and their frequencies.
- **(b)** Recipe size distribution and average recipe size.
- **(c)** Cumulative distribution of recipe size."""
))

cells.append(nbf.v4.new_markdown_cell(
"""## Q2(a): Unique ingredients and their frequencies

Using the (Recipe ID) — (Ingredient Name) mapping from Q1(c), count how many distinct
recipes each ingredient name appears in, and report the total number of unique ingredients."""
))

cells.append(nbf.v4.new_code_cell(
"""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

mapping_df = pd.read_csv("../data/processed/Q1c_recipe_ingredient_mapping.csv")

freq = mapping_df["ingredient_name"].value_counts().rename_axis("ingredient_name").reset_index(name="frequency")
n_unique = freq.shape[0]
print(f"Number of unique ingredients: {n_unique}")
freq.head(20)"""
))

cells.append(nbf.v4.new_code_cell(
"""os.makedirs("../results", exist_ok=True)
Q2A_OUT_CSV = "../results/Q2a_unique_ingredients_frequency.csv"
freq.to_csv(Q2A_OUT_CSV, index=False)
print(f"Saved {n_unique} unique ingredients with frequencies to {Q2A_OUT_CSV}")"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## Q2(b): Recipe size distribution

"Recipe size" = number of (distinct) ingredients in a recipe, taken from the
(Recipe ID) — (Ingredient Name) mapping of Q1(c). We plot the distribution and
report the average recipe size, `s`."""
))

cells.append(nbf.v4.new_code_cell(
"""recipe_sizes = mapping_df.groupby("recipe_id").size()

s_exact = recipe_sizes.mean()
s = round(s_exact)
print(f"Number of recipes: {len(recipe_sizes)}")
print(f"Average recipe size (s) = {s_exact:.2f} ingredients -> rounded s = {s}")
print(f"Median recipe size = {recipe_sizes.median():.1f}, min = {recipe_sizes.min()}, max = {recipe_sizes.max()}")"""
))

cells.append(nbf.v4.new_code_cell(
'''PRIMARY = "#3E7CB1"
AVG_COLOR = "#D1495B"

fig, ax = plt.subplots(figsize=(9, 5.5))

max_size = int(recipe_sizes.max())
bins = range(1, max_size + 2)
ax.hist(recipe_sizes, bins=bins, color=PRIMARY, edgecolor="white", linewidth=0.6, align="left")

ax.axvline(s, color=AVG_COLOR, linestyle="--", linewidth=2, label=f"Average size (s) = {s} (rounded)")

ax.set_xlabel("Recipe size (number of ingredients)", fontsize=12)
ax.set_ylabel("Number of recipes", fontsize=12)
ax.set_title("Recipe Size Distribution", fontsize=14, fontweight="bold")
ax.legend(frameon=False, fontsize=11)
ax.grid(axis="y", color="#000000", alpha=0.08, linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("../results/Q2b_recipe_size_distribution.png", dpi=200)
plt.show()
print("Saved to ../results/Q2b_recipe_size_distribution.png")'''
))

cells.append(nbf.v4.new_markdown_cell(
"""## Q2(c): Cumulative distribution of recipe size

CDF of recipe size: for each recipe size `x`, what fraction of recipes have size <= x."""
))

cells.append(nbf.v4.new_code_cell(
"""sorted_sizes = np.sort(recipe_sizes.values)
cdf = np.arange(1, len(sorted_sizes) + 1) / len(sorted_sizes)"""
))

cells.append(nbf.v4.new_code_cell(
'''fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(sorted_sizes, cdf, color=PRIMARY, linewidth=2.5, solid_capstyle="round")

ax.set_xlabel("Recipe size (number of ingredients)", fontsize=12)
ax.set_ylabel("Cumulative fraction of recipes", fontsize=12)
ax.set_title("Cumulative Distribution of Recipe Size", fontsize=14, fontweight="bold")
ax.set_ylim(0, 1.02)
ax.grid(color="#000000", alpha=0.08, linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("../results/Q2c_cumulative_distribution.png", dpi=200)
plt.show()
print("Saved to ../results/Q2c_cumulative_distribution.png")'''
))

nb["cells"] = cells
with open("notebooks/Q2.ipynb", "w") as f:
    nbf.write(nb, f)
print("wrote notebooks/Q2.ipynb")
