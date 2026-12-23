import os
import torch
from transformers import AutoModelForSequenceClassification
from config import MODEL_NAME, NUM_CLASSES, EPOCHS, LEARNING_RATE, DEVICE, CHECKPOINT_PATH
from dataset import create_dataloaders


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total


def train():
    print(f"Cihaz: {DEVICE}")
    train_loader, test_loader, _, _ = create_dataloaders()

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_CLASSES
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            if (step + 1) % 50 == 0:
                print(f"Epoch {epoch+1} | Adım {step+1}/{len(train_loader)} | Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        test_acc = evaluate(model, test_loader)
        print(f"==> Epoch {epoch+1}/{EPOCHS} Bitti | Train Loss: {avg_loss:.4f} | Test Acc: %{test_acc*100:.2f}\n")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"Model kaydedildi: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    train()