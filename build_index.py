"""
2.000 AG News test haberinin 768 boyutlu L2-normalize embedding indeksini
önceden hesaplayıp Hugging Face Spaces'te anında yüklenmesi için kaydeder.
"""

import os
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification
from config import MODEL_NAME, NUM_CLASSES, DEVICE, CHECKPOINT_PATH
from dataset import create_dataloaders
from search import mean_pooling


@torch.inference_mode()
def main():
    _, test_loader, _, test_subset = create_dataloaders()

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_CLASSES
    )
    model.load_state_dict(
        torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
    )
    model.to(DEVICE).eval()

    all_embeddings = []
    for batch in test_loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        hidden = model.distilbert(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        emb = F.normalize(mean_pooling(hidden, attention_mask), p=2, dim=-1)
        all_embeddings.append(emb.half().cpu())  # float16 (~3 MB, çok hızlı yüklenir)

    os.makedirs("index", exist_ok=True)
    payload = {
        "embeddings": torch.cat(all_embeddings, dim=0),
        "texts": list(test_subset["text"]),
        "labels": list(test_subset["label"]),
    }
    out_path = "index/news_index.pt"
    torch.save(payload, out_path)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"İndeks kaydedildi: {out_path} ({size_mb:.2f} MB) | Şekil: {payload['embeddings'].shape}")


if __name__ == "__main__":
    main()
