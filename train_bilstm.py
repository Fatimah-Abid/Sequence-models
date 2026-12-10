import torch
import torch.nn as nn
from torch.optim import Adam
from datasets import load_dataset

from utils import build_vocab
from imdb_dataset import create_dataloaders
from models.bilstm import SentimentBiLSTM


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 64
MAX_LENGTH = 200
VOCAB_SIZE = 20000

EMBEDDING_DIM = 128
HIDDEN_DIM = 128

EPOCHS = 5
LEARNING_RATE = 0.001


print("Using device:", DEVICE)

print("Loading IMDB dataset...")

train_dataset = load_dataset(
    "stanfordnlp/imdb",
    split="train"
).shuffle(seed=42).select(range(5000))

test_dataset = load_dataset(
    "stanfordnlp/imdb",
    split="test"
).shuffle(seed=42).select(range(1000))


print("Building vocabulary...")

vocab = build_vocab(
    train_dataset,
    VOCAB_SIZE
)

print("Vocabulary size:", len(vocab))


print("Creating DataLoaders...")

train_loader, test_loader = create_dataloaders(
    train_dataset,
    test_dataset,
    vocab,
    batch_size=BATCH_SIZE,
    max_length=MAX_LENGTH
)


print("Creating BiLSTM model...")

model = SentimentBiLSTM(
    vocab_size=len(vocab),
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM
).to(DEVICE)


criterion = nn.BCEWithLogitsLoss()

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


print("Starting BiLSTM training...")


for epoch in range(EPOCHS):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for x, y in train_loader:

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(x)

        loss = criterion(
            outputs,
            y
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        predictions = (
            torch.sigmoid(outputs) >= 0.5
        ).float()

        correct += (
            predictions == y
        ).sum().item()

        total += y.size(0)


    accuracy = correct / total

    average_loss = (
        total_loss / len(train_loader)
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"| Loss: {average_loss:.4f} "
        f"| Accuracy: {accuracy:.4f}"
    )


torch.save(
    model.state_dict(),
    "models/bilstm_imdb.pth"
)

print("BiLSTM model saved successfully.")