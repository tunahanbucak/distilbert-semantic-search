import torch

MODEL_NAME = "distilbert-base-uncased"
NUM_CLASSES = 4
CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

MAX_LENGTH = 128
BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 2e-5

TRAIN_SAMPLES = 8000
TEST_SAMPLES = 2000

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CHECKPOINT_PATH = "checkpoints/distilbert_agnews.pt"