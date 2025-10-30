import pandas as pd
import re

# Load seed keywords
seeds = [s.strip() for s in open("seed_keywords.txt") if s.strip()]

# Load preprocessed comments
df = pd.read_csv("github_comments_filtered.csv", dtype=str)

# Build regex pattern
pattern = "|".join(rf"\b{re.escape(s)}\b" for s in seeds)

# Find comments that match at least one keyword
df_seed = df[df["Comment_clean"].str.contains(pattern, case=False, na=False)].copy()

df_seed.to_csv("seed_matches.csv", index=False)
print("Seed matches found:", len(df_seed))
