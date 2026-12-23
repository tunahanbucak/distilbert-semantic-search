import torch
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from transformers import AutoModelForSequenceClassification
from config import MODEL_NAME, NUM_CLASSES, CLASS_NAMES, DEVICE, CHECKPOINT_PATH
from dataset import create_dataloaders


def run_evaluation():
    _, test_loader, _, test_subset = create_dataloaders()

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_CLASSES
    )
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()

    all_preds, all_labels = [], []
    with torch.inference_mode():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            preds = torch.argmax(logits, dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(batch["labels"].tolist())

    # 1. Precision / Recall / F1 Raporu
    print("\n=== SINIFLANDIRMA RAPORU ===")
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES, digits=4))

    # 2. Confusion Matrix kaydet
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(cmap="Blues")
    plt.title("DistilBERT — AG News Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("Confusion matrix kaydedildi: confusion_matrix.png")

    # 3. Hata Analizi: Yanlış tahmin edilen ilk 5 haber
    print("\n=== HATA ANALİZİ (İLK 5 YANLIŞ TAHMİN) ===")
    shown = 0
    for idx, (true_y, pred_y) in enumerate(zip(all_labels, all_preds)):
        if true_y != pred_y:
            print(f"\n[{shown+1}] Gerçek: {CLASS_NAMES[true_y]} | Tahmin: {CLASS_NAMES[pred_y]}")
            print(f"    Metin: {test_subset[idx]['text'][:180]}...")
            shown += 1
            if shown == 5:
                break


if __name__ == "__main__":
    run_evaluation()