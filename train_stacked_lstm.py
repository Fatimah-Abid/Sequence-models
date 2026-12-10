import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import random_split
from datasets import load_dataset

from utils import build_vocab
from imdb_dataset import IMDBDataset
from models.stacked_lstm import StackedLSTM


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 64
MAX_LENGTH = 200
VOCAB_SIZE = 20000

EMBEDDING_DIM = 128
HIDDEN_DIM = 128

EPOCHS = 10
LEARNING_RATE = 0.001

PATIENCE = 2


print("Using device:", DEVICE)

print("Loading IMDB dataset...")


full_train_dataset = load_dataset(
    "stanfordnlp/imdb",
    split="train"
).shuffle(seed=42).select(range(5000))


test_dataset = load_dataset(
    "stanfordnlp/imdb",
    split="test"
).shuffle(seed=42).select(range(1000))


print("Building vocabulary...")

vocab = build_vocab(
    full_train_dataset,
    VOCAB_SIZE
)

print("Vocabulary size:", len(vocab))


# Create PyTorch dataset
full_dataset = IMDBDataset(
    full_train_dataset,
    vocab,
    MAX_LENGTH
)


# Train / Validation split
train_size = int(
    0.8 * len(full_dataset)
)

validation_size = (
    len(full_dataset) - train_size
)


train_data, validation_data = random_split(
    full_dataset,
    [train_size, validation_size],
    generator=torch.Generator().manual_seed(42)
)


print(
    "Training samples:",
    len(train_data)
)

print(
    "Validation samples:",
    len(validation_data)
)

print(
    "Test samples:",
    len(test_dataset)
)


# Test dataset
test_data = IMDBDataset(
    test_dataset,
    vocab,
    MAX_LENGTH
)


train_loader = torch.utils.data.DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_loader = torch.utils.data.DataLoader(
    validation_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = torch.utils.data.DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)


print("Creating Stacked LSTM model...")


model = StackedLSTM(
    vocab_size=len(vocab),
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM
).to(DEVICE)


criterion = nn.BCEWithLogitsLoss()

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


best_validation_loss = float("inf")

patience_counter = 0


print("\nStarting training...")


for epoch in range(EPOCHS):

    # -------------------------
    # Training
    # -------------------------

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


    train_loss = (
        total_loss / len(train_loader)
    )

    train_accuracy = (
        correct / total
    )


    # -------------------------
    # Validation
    # -------------------------

    model.eval()

    validation_loss = 0

    with torch.no_grad():

        for x, y in validation_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            outputs = model(x)

            loss = criterion(
                outputs,
                y
            )

            validation_loss += loss.item()


    validation_loss /= len(
        validation_loader
    )


    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"| Train Loss: {train_loss:.4f} "
        f"| Train Accuracy: {train_accuracy:.4f} "
        f"| Validation Loss: {validation_loss:.4f}"
    )


    # -------------------------
    # Checkpointing
    # -------------------------

    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss

        patience_counter = 0

        torch.save(
            model.state_dict(),
            "models/best_stacked_lstm_imdb.pth"
        )

        print(
            "✓ Best model saved."
        )

    else:

        patience_counter += 1

        print(
            f"No improvement. "
            f"Patience: "
            f"{patience_counter}/{PATIENCE}"
        )


    # -------------------------
    # Early stopping
    # -------------------------

    if patience_counter >= PATIENCE:

        print(
            "\nEarly stopping triggered."
        )

        break


print("\nTraining completed.")

print(
    "Best model saved at:",
    "models/best_stacked_lstm_imdb.pth"
)