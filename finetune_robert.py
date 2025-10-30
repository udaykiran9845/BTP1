import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
import torch
from torch.utils.data import Dataset

# -------------------------------
# Custom PyTorch dataset
# -------------------------------
class CommentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

# -------------------------------
# Main function
# -------------------------------
def main():
    FILE = "llm_gender_labeled.csv"   # Your merged CSV file name

    print("✅ Loading data...")
    df = pd.read_csv(FILE)

    # Detect correct columns
    if "Comment_clean" in df.columns:
        text_col = "Comment_clean"
    elif "Comment" in df.columns:
        text_col = "Comment"
    else:
        raise ValueError("❌ No 'Comment_clean' or 'Comment' column found!")

    if "is_gender" not in df.columns:
        raise ValueError("❌ 'is_gender' column not found in dataset. Add it (1=gender, 0=not gender).")

    # Drop rows with missing data
    df = df.dropna(subset=[text_col, "is_gender"])
    df["is_gender"] = df["is_gender"].astype(int)

    print(f"📊 Total comments: {len(df)}")

    # Train-test split
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["is_gender"])
    print(f"🧠 Train={len(train_df)} | Test={len(test_df)}")

    # Load tokenizer and model
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    model = RobertaForSequenceClassification.from_pretrained("roberta-base", num_labels=2)

    # Create dataset objects
    train_dataset = CommentDataset(train_df[text_col].tolist(), train_df["is_gender"].tolist(), tokenizer)
    test_dataset = CommentDataset(test_df[text_col].tolist(), test_df["is_gender"].tolist(), tokenizer)

    # Training settings
    training_args = TrainingArguments(
    output_dir="./roberta_gender_model",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    do_eval=True,              # ✅ replaces evaluation_strategy
    save_total_limit=2,
    logging_dir="./logs",
    logging_steps=50
    )


    # Define trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer
    )

    # Train
    print("🚀 Training started...")
    trainer.train()

    # Evaluate
    print("📈 Evaluating model...")
    preds = trainer.predict(test_dataset)
    y_pred = preds.predictions.argmax(-1)
    print(classification_report(test_df["is_gender"], y_pred, digits=3))
    print(f"✅ Accuracy: {accuracy_score(test_df['is_gender'], y_pred):.3f}")

    # Save
    model.save_pretrained("./roberta_gender_model")
    tokenizer.save_pretrained("./roberta_gender_model")
    print("💾 Model saved to ./roberta_gender_model")

if __name__ == "__main__":
    main()

