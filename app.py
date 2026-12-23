import os
import torch
import torch.nn.functional as F
import gradio as gr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HF_MODEL_ID = "tunahanbucakk/distilbert-agnews-classifier"
CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
MAX_LENGTH = 128
INDEX_PATH = os.environ.get("NEWS_INDEX_PATH", "index/news_index.pt")

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

# 1. Modeli ve tokenizer'ı doğrudan Hugging Face Hub'dan yükle (Singleton)
tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL_ID).to(device)
model.eval()

# 2. Önceden hesaplanmış 2.000 haberlik vektör indeksini yükle
index_data = torch.load(INDEX_PATH, map_location="cpu", weights_only=False)
INDEX_EMBEDDINGS = index_data["embeddings"].float()  # (2000, 768)
INDEX_TEXTS = index_data["texts"]
INDEX_LABELS = index_data["labels"]


def mean_pooling(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    summed = (token_embeddings * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


@torch.inference_mode()
def analyze_and_search(query: str, top_k: int = 3):
    if not query or not query.strip():
        return {}, "Lütfen analiz etmek ve benzer haberleri aramak için bir İngilizce metin girin."

    encoded = tokenizer(
        query.strip(),
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    # 1. Kategori Sınıflandırma
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    probs = F.softmax(logits, dim=-1)[0].cpu().tolist()
    label_scores = {CLASS_NAMES[i]: round(probs[i], 4) for i in range(len(CLASS_NAMES))}

    # 2. Mean Pooling + Cosine Similarity ile Anlamsal Arama
    hidden = model.distilbert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    query_emb = F.normalize(mean_pooling(hidden, attention_mask), p=2, dim=-1).cpu()
    scores = torch.matmul(INDEX_EMBEDDINGS, query_emb.T).squeeze(-1)
    top_scores, top_indices = torch.topk(scores, k=int(top_k))

    cards = []
    for rank, (score, idx) in enumerate(zip(top_scores.tolist(), top_indices.tolist()), 1):
        cat = CLASS_NAMES[INDEX_LABELS[idx]]
        text = INDEX_TEXTS[idx]
        cards.append(
            f"### #{rank} · `{cat}` · Cosine Benzerliği: `{score:.4f}`\n"
            f"> {text}\n"
        )

    results_md = "\n---\n".join(cards)
    return label_scores, results_md


with gr.Blocks(title="DistilBERT News Classifier & Semantic Search") as demo:
    gr.Markdown(
        """
        # DistilBERT News Classifier & Mini Semantic Search
        Fine-tune edilmiş **[`tunahanbucakk/distilbert-agnews-classifier`](https://huggingface.co/tunahanbucakk/distilbert-agnews-classifier)**
        (`%90.85` Test Accuracy · `0.9094` Macro F1) modeliyle **haber kategorisi tahmini** ve 2.000 test haberi üzerinde
        **Mean Pooling + Cosine Similarity** anlamsal arama motoru.
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            query_input = gr.Textbox(
                label="İngilizce Haber Başlığı veya Sorgu",
                placeholder="Örn: Apple launches new artificial intelligence chip for laptops",
                lines=3,
            )
            top_k_slider = gr.Slider(
                minimum=1, maximum=5, value=3, step=1, label="Getirilecek Benzer Haber Sayısı (Top-K)"
            )
            run_btn = gr.Button("Analiz Et & Anlamsal Ara", variant="primary")

        with gr.Column(scale=1):
            label_output = gr.Label(num_top_classes=4, label="Kategori Tahmini (Fine-Tuned DistilBERT)")

    results_output = gr.Markdown(label="En Benzer Haberler (Cosine Similarity)")

    gr.Examples(
        examples=[
            ["Apple launches new artificial intelligence chip for laptops", 3],
            ["Champions League final goal in extra time", 3],
            ["Central bank raises interest rates amid inflation fears", 3],
            ["United Nations summit discusses peace negotiations in Europe", 3],
        ],
        inputs=[query_input, top_k_slider],
        outputs=[label_output, results_output],
        fn=analyze_and_search,
        cache_examples=False,
    )

    run_btn.click(fn=analyze_and_search, inputs=[query_input, top_k_slider], outputs=[label_output, results_output])
    query_input.submit(fn=analyze_and_search, inputs=[query_input, top_k_slider], outputs=[label_output, results_output])


if __name__ == "__main__":
    demo.launch()
