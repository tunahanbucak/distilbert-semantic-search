import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
from config import (
    MODEL_NAME, MAX_LENGTH, BATCH_SIZE,
    TRAIN_SAMPLES, TEST_SAMPLES, CLASS_NAMES
)


class AGNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoded = self.tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),           # (128,)
            "attention_mask": encoded["attention_mask"].squeeze(0), # (128,)
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def create_dataloaders():
    ds = load_dataset("fancyzhx/ag_news")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Karıştırıp hızlı eğitim için dengeli alt küme seçiyoruz
    train_subset = ds["train"].shuffle(seed=42).select(range(TRAIN_SAMPLES))
    test_subset = ds["test"].shuffle(seed=42).select(range(TEST_SAMPLES))

    train_dataset = AGNewsDataset(train_subset["text"], train_subset["label"], tokenizer)
    test_dataset = AGNewsDataset(test_subset["text"], test_subset["label"], tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, test_loader, tokenizer, test_subset


if __name__ == "__main__":
    train_loader, test_loader, tokenizer, _ = create_dataloaders()
    batch = next(iter(train_loader))
    print("Batch input_ids:", batch["input_ids"].shape)
    print("Batch attention_mask:", batch["attention_mask"].shape)
    print("Batch labels:", batch["labels"].shape)
    print("Örnek ilk etiket:", CLASS_NAMES[batch["labels"][0].item()])