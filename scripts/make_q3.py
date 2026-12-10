import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
"""# Q3: Frequency–Rank Distribution of Ingredients

**(a)** Rank ingredients by descending frequency (rank 1 = most common ingredient) and
plot frequency against rank on a log-log scale — the standard way to reveal a
Zipf-like (power-law) pattern in ingredient usage."""
))

cells.append(nbf.v4.new_code_cell(
"""import pandas as pd
import matplotlib.pyplot as plt
import os

freq = pd.read_csv("../results/Q2a_unique_ingredients_frequency.csv")
freq = freq.sort_values("frequency", ascending=False).reset_index(drop=True)
freq["rank"] = freq.index + 1
freq.head(10)"""
))

cells.append(nbf.v4.new_code_cell(
'''PRIMARY = "#3E7CB1"

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(freq["rank"], freq["frequency"], s=14, color=PRIMARY, alpha=0.75, edgecolors="none")
ax.set_xscale("log")
ax.set_yscale("log")

ax.set_xlabel("Rank (log scale)", fontsize=12)
ax.set_ylabel("Frequency (log scale)", fontsize=12)
ax.set_title("Ingredient Frequency–Rank Distribution", fontsize=14, fontweight="bold")
ax.grid(True, which="both", color="#000000", alpha=0.08, linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
os.makedirs("../results", exist_ok=True)
plt.savefig("../results/Q3a_frequency_rank_distribution.png", dpi=200)
plt.savefig("../results/Q3a_frequency_rank_distribution.svg")
plt.show()
print("Saved to ../results/Q3a_frequency_rank_distribution.png and .svg")'''
))

nb["cells"] = cells
with open("notebooks/Q3.ipynb", "w") as f:
    nbf.write(nb, f)
print("wrote notebooks/Q3.ipynb")
