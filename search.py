import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification
from config import MODEL_NAME, NUM_CLASSES, CLASS_NAMES, MAX_LENGTH, DEVICE, CHECKPOINT_PATH
from dataset import create_dataloaders


def mean_pooling(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """[PAD] token'larını dışarıda bırakarak gerçek kelimelerin ortalama embedding'ini alır."""
    mask = attention_mask.unsqueeze(-1).float()                    # (B, T, 1)
    summed = (token_embeddings * mask).sum(dim=1)                  # (B, 768)
    counts = mask.sum(dim=1).clamp(min=1e-9)                       # (B, 1)
    return summed / counts                                         # (B, 768)


@torch.inference_mode()
def build_index(model, test_loader):
    """2.000 test haberinin 768 boyutlu normalize embedding indeksini çıkarır."""
    all_embeddings = []
    for batch in test_loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)

        hidden = model.distilbert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        emb = mean_pooling(hidden, attention_mask)
        emb = F.normalize(emb, p=2, dim=-1)                        # Cosine similarity için L2 normalize
        all_embeddings.append(emb.cpu())

    return torch.cat(all_embeddings, dim=0)                        # (2000, 768)


@torch.inference_mode()
def search(query: str, model, tokenizer, index_embeddings, test_subset, top_k: int = 3):
    encoded = tokenizer(
        query, padding="max_length", truncation=True,
        max_length=MAX_LENGTH, return_tensors="pt"
    )
    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)

    # 1. Sorgunun kategorisini tahmin et
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    probs = F.softmax(logits, dim=-1)[0]
    pred_idx = torch.argmax(probs).item()

    # 2. Sorgunun 768 boyutlu anlam vektörünü çıkar
    hidden = model.distilbert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    query_emb = F.normalize(mean_pooling(hidden, attention_mask), p=2, dim=-1).cpu()

    # 3. Cosine Similarity = normalize vektörlerin nokta çarpımı (tek seferde 2000 haberle!)
    scores = torch.matmul(index_embeddings, query_emb.T).squeeze(-1)
    top_scores, top_indices = torch.topk(scores, k=top_k)

    print(f"\nSorgu: \"{query}\"")
    print(f"Tahmini Kategori: {CLASS_NAMES[pred_idx]} (Güven: %{probs[pred_idx]*100:.1f})")
    print("-" * 65)
    for rank, (score, idx) in enumerate(zip(top_scores.tolist(), top_indices.tolist()), 1):
        item = test_subset[idx]
        print(f"  {rank}. [Benzerlik: {score:.4f} | {CLASS_NAMES[item['label']]}] {item['text'][:130]}...")


if __name__ == "__main__":
    _, test_loader, tokenizer, test_subset = create_dataloaders()

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_CLASSES)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()

    print("2.000 haberin vektör indeksi hazırlanıyor...")
    index_embeddings = build_index(model, test_loader)
    print(f"İndeks hazır! Şekil: {index_embeddings.shape}")

    demo_queries = [
        "Apple launches new artificial intelligence chip for laptops",
        "Champions League final goal in extra time",
        "Central bank raises interest rates amid inflation fears",
    ]
    for q in demo_queries:
        search(q, model, tokenizer, index_embeddings, test_subset)