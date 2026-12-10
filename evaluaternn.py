import torch
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from utils import build_vocab
from imdb_dataset import create_dataloaders
from models.rnn import SentimentRNN


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)

train_dataset = load_dataset(
    "stanfordnlp/imdb",
    split="train"
).shuffle(seed=42).select(range(5000))

test_dataset = load_dataset(
    "stanfordnlp/imdb",
    split="test"
).shuffle(seed=42).select(range(1000))
vocab = build_vocab(
    train_dataset,
    20000
)

_, test_loader = create_dataloaders(
    train_dataset,
    test_dataset,
    vocab,
    batch_size=64,
    max_length=200
)

model = SentimentRNN(
    vocab_size=len(vocab),
    embedding_dim=128,
    hidden_dim=128
).to(DEVICE)

model.load_state_dict(
    torch.load(
        "models/rnn_imdb.pth",
        map_location=DEVICE
    )
)

model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():

    for x, y in test_loader:

        x = x.to(DEVICE)

        outputs = model(x)

        predictions = (
            torch.sigmoid(outputs) >= 0.5
        ).int()

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            y.numpy().astype(int)
        )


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


print("\n===== RNN TEST RESULTS =====")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nConfusion Matrix:")
print(cm)