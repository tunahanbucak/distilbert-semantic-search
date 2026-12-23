"""
Fine-tune edilmiş DistilBERT modelini ve tokenizer'ı Hugging Face Hub'a yükler.

Kullanım:
    1. Terminalde giriş yap:
       hf auth login
       (huggingface.co/settings/tokens adresinden 'Write' yetkili token oluşturup yapıştır)
    2. Aşağıdaki HF_REPO_ID değişkenini kendi Hugging Face kullanıcı adınla kontrol et
    3. Çalıştır:
       python push_to_hub.py
"""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from config import MODEL_NAME, NUM_CLASSES, CLASS_NAMES, CHECKPOINT_PATH

HF_REPO_ID = "tunahanbucakk/distilbert-agnews-classifier"


def push():
    id2label = {i: name for i, name in enumerate(CLASS_NAMES)}
    label2id = {name: i for i, name in enumerate(CLASS_NAMES)}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_CLASSES,
        id2label=id2label,
        label2id=label2id,
    )
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True))

    print(f"Model ve tokenizer yükleniyor → https://huggingface.co/{HF_REPO_ID}")
    model.push_to_hub(HF_REPO_ID)
    tokenizer.push_to_hub(HF_REPO_ID)
    print("Başarıyla yayınlandı!")


if __name__ == "__main__":
    push()
