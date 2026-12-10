import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from utils import build_vocab
from imdb_dataset import IMDBDataset
from models.stacked_lstm import StackedLSTM


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 64
MAX_LENGTH = 200
VOCAB_SIZE = 20000

print("Using device:", DEVICE)

# -------------------------
# Load test dataset
# -------------------------

print("Loading IMDB test dataset...")

train_dataset = load_dataset(
    "stanfordnlp/imdb",
    split="train"
).shuffle(seed=42).select(range(5000))

test_dataset = load_dataset(
    "stanfordnlp/imdb",
    split="test"
).shuffle(seed=42).select(range(1000)
)

# -------------------------
# Build vocabulary
# -------------------------

print("Building vocabulary...")

vocab = build_vocab(
    train_dataset,
    VOCAB_SIZE
)

print("Vocabulary size:", len(vocab))

# -------------------------
# Create test dataset
# -------------------------

test_data = IMDBDataset(
    test_dataset,
    vocab,
    MAX_LENGTH
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# -------------------------
# Load model
# -------------------------

print("Loading Stacked LSTM model...")

model = StackedLSTM(
    vocab_size=len(vocab),
    embedding_dim=128,
    hidden_dim=128
).to(DEVICE)

model.load_state_dict(
    torch.load(
        "models/best_stacked_lstm_imdb.pth",
        map_location=DEVICE
    )
)

model.eval()

# -------------------------
# Prediction
# -------------------------

all_predictions = []
all_labels = []

print("Running evaluation...")

with torch.no_grad():

    for x, y in test_loader:

        x = x.to(DEVICE)

        outputs = model(x)

        probabilities = torch.sigmoid(outputs)

        predictions = (
            probabilities >= 0.5
        ).int()

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            y.numpy().astype(int)
        )

# -------------------------
# Metrics
# -------------------------

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions
)

recall = recall_score(
    all_labels,
    all_predictions
)

f1 = f1_score(
    all_labels,
    all_predictions
)

cm = confusion_matrix(
    all_labels,
    all_predictions
)

# -------------------------
# Results
# -------------------------

print("\n===== STACKED LSTM TEST RESULTS =====")

print(
    f"Accuracy : {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall   : {recall:.4f}"
)

print(
    f"F1 Score : {f1:.4f}"
)

print("\nConfusion Matrix:")

print(cm)