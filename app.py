import os
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HF_MODEL_ID = "tunahanbucakk/distilbert-agnews-classifier"
CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
MAX_LENGTH = 128

BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = Path(os.environ.get("NEWS_INDEX_PATH", str(BASE_DIR / "index" / "news_index.pt")))
HTML_PATH = BASE_DIR / "static" / "index.html"

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)

# 1. Model ve Tokenizer'ı Singleton olarak tek seferde belleğe al
tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL_ID).to(DEVICE)
model.eval()

# 2. Önceden hesaplanmış 2.000 haberlik float16 vektör indeksini belleğe al
index_data = torch.load(INDEX_PATH, map_location="cpu", weights_only=False)
INDEX_EMBEDDINGS = index_data["embeddings"].float()  # (2000, 768)
INDEX_TEXTS: List[str] = index_data["texts"]
INDEX_LABELS: List[int] = index_data["labels"]


def mean_pooling(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    summed = (token_embeddings * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


class AnalyzeRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000, description="Analiz edilecek İngilizce metin")
    top_k: int = Field(3, ge=1, le=5, description="Getirilecek en benzer haber sayısı")


class SearchMatch(BaseModel):
    category: str
    similarity: float
    text: str


class AnalyzeResponse(BaseModel):
    predicted_category: str
    confidence: float
    probabilities: Dict[str, float]
    inference_time_ms: int
    matches: List[SearchMatch]


app = FastAPI(
    title="DistilBERT News Classifier & Semantic Search API",
    description="Fine-tuned DistilBERT (AG News) kategori tahmini ve Cosine Similarity anlamsal arama servisi.",
    version="1.0.0",
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> HTMLResponse:
    return HTMLResponse(content=HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": HF_MODEL_ID,
        "device": DEVICE.upper(),
        "indexed_articles": len(INDEX_TEXTS),
    }


@app.post("/api/analyze", response_model=AnalyzeResponse)
@torch.inference_mode()
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Sorgu boş olamaz.")

    start = time.perf_counter()

    encoded = tokenizer(
        query,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)

    # 1. Tek ileri geçişte hem hidden state hem sınıflandırma logits hesapla
    hidden = model.distilbert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    pooled_cls = hidden[:, 0]
    pre_cls = F.relu(model.pre_classifier(pooled_cls))
    logits = model.classifier(pre_cls)

    probs = F.softmax(logits, dim=-1)[0].cpu().tolist()
    pred_idx = int(torch.argmax(logits, dim=-1).item())

    # 2. Mean Pooling + Cosine Similarity ile Top-K anlamsal eşleşme
    query_emb = F.normalize(mean_pooling(hidden, attention_mask), p=2, dim=-1).cpu()
    scores = torch.matmul(INDEX_EMBEDDINGS, query_emb.T).squeeze(-1)
    top_scores, top_indices = torch.topk(scores, k=req.top_k)

    elapsed_ms = round((time.perf_counter() - start) * 1000)

    matches = [
        SearchMatch(
            category=CLASS_NAMES[INDEX_LABELS[idx]],
            similarity=round(float(score), 4),
            text=INDEX_TEXTS[idx],
        )
        for score, idx in zip(top_scores.tolist(), top_indices.tolist())
    ]

    return AnalyzeResponse(
        predicted_category=CLASS_NAMES[pred_idx],
        confidence=round(float(probs[pred_idx]), 4),
        probabilities={CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(CLASS_NAMES))},
        inference_time_ms=elapsed_ms,
        matches=matches,
    )
