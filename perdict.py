import pandas as pd
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from tqdm import tqdm

# === Paths ===
MODEL_PATH = "./roberta_gender_model"
CSV_FILE = "merged.csv"     # change to your actual file name
OUTPUT_FILE = "predicted_1000_comments.csv"

# === Load model & tokenizer ===
print("🔍 Loading model...")
tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
model = RobertaForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# === Load first 1000 comments ===
print("📂 Loading first 1000 comments from CSV...")
df = pd.read_csv(CSV_FILE, nrows=100000)

# Detect the text/comment column automatically
possible_cols = ['Comment_clean', 'Comment', 'comment', 'body', 'text', 'message', 'content']
text_col = None
for col in possible_cols:
    if col in df.columns:
        text_col = col
        break

if not text_col:
    raise ValueError(f"No text column found. Available columns: {list(df.columns)}")

print(f"🧠 Using column '{text_col}' for text input.")

# === Prediction function ===
def predict_comment_batch(texts, batch_size=16):
    predictions = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Predicting"):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            labels = torch.argmax(probs, dim=1).tolist()
            confs = probs.max(dim=1).values.tolist()
        for label, conf in zip(labels, confs):
            predictions.append({
                "is_gender_pred": label,
                "confidence": round(conf, 3)
            })
    return predictions

# === Run predictions ===
texts = df[text_col].fillna("").astype(str).tolist()
results = predict_comment_batch(texts)

# Merge predictions back into DataFrame
pred_df = pd.DataFrame(results)
df = pd.concat([df, pred_df], axis=1)

# === Save output ===
df.to_csv(OUTPUT_FILE, index=False)
print(f"✅ Saved predictions for {len(df)} comments → {OUTPUT_FILE}")
