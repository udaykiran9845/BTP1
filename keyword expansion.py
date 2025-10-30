# expand_keywords_keybert.py
import pandas as pd
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer
import random

# settings
SEED_MATCHES = "seed_matches.csv"            # your 2656-row file
OUTPUT_CAND = "candidate_gender_keywords.csv" 

def main():
    df = pd.read_csv(SEED_MATCHES, dtype=str)
    texts = df['Comment_clean'].dropna().astype(str).tolist()
    random.seed(42)
    sample_texts = texts if len(texts) <= 2000 else random.sample(texts, 2000)
    # load embedding model (quality) — will take some RAM/time
    emb = SentenceTransformer("all-mpnet-base-v2")
    kb = KeyBERT(model=emb)
    kw_scores = {}
    for i, t in enumerate(sample_texts):
        if i % 200 == 0:
            print("processed", i, "/", len(sample_texts))
        try:
            kws = kb.extract_keywords(t, keyphrase_ngram_range=(1,3), stop_words='english', use_mmr=True, diversity=0.6, top_n=8)
            for k, score in kws:
                k = k.lower().strip()
                kw_scores[k] = max(kw_scores.get(k, 0.0), score)
        except Exception as e:
            continue

    # combine with seeds (if you want)
    seeds = set()
    try:
        # if you have seed file
        with open("seed_keywords.txt") as f:
            seeds.update([x.strip().lower() for x in f if x.strip()])
    except Exception:
        pass

    ranked = sorted(kw_scores.items(), key=lambda x: -x[1])
    candidates = list(seeds) + [k for k,_ in ranked]
    # keep unique
    seen = set()
    final = []
    for k in candidates:
        if k not in seen:
            seen.add(k)
            final.append(k)
    pd.Series(final).to_csv(OUTPUT_CAND, index=False, header=False)
    print("Saved", OUTPUT_CAND, "count=", len(final))

if __name__=="__main__":
    main()
