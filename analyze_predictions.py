import torch
from datasets import load_dataset

from utils import build_vocab, encode_text, pad_sequence
from models.lstm import SentimentLSTM


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# Load the same shuffled test set
test_dataset = load_dataset(
    "stanfordnlp/imdb",
    split="test"
).shuffle(seed=42).select(range(1000))


# Build vocabulary from training data
train_dataset = load_dataset(
    "stanfordnlp/imdb",
    split="train"
).shuffle(seed=42).select(range(5000)
)

vocab = build_vocab(
    train_dataset,
    20000
)


# Create model
model = SentimentLSTM(
    vocab_size=len(vocab),
    embedding_dim=128,
    hidden_dim=128
).to(DEVICE)


model.load_state_dict(
    torch.load(
        "models/lstm_imdb.pth",
        map_location=DEVICE
    )
)

model.eval()


incorrect_predictions = []


with torch.no_grad():

    for item in test_dataset:

        text = item["text"]
        actual_label = item["label"]

        encoded = encode_text(
            text,
            vocab
        )

        padded = pad_sequence(
            encoded,
            max_length=200
        )

        x = torch.tensor(
            padded,
            dtype=torch.long
        ).unsqueeze(0).to(DEVICE)

        output = model(x)

        probability = torch.sigmoid(
            output
        ).item()

        predicted_label = int(
            probability >= 0.5
        )

        if predicted_label != actual_label:

            incorrect_predictions.append({
                "text": text,
                "actual": actual_label,
                "predicted": predicted_label,
                "probability": probability
            })


print("\n===== INCORRECT PREDICTIONS =====")

print(
    "Total incorrect:",
    len(incorrect_predictions)
)


for i, item in enumerate(
    incorrect_predictions[:10]
):

    actual = (
        "Positive"
        if item["actual"] == 1
        else "Negative"
    )

    predicted = (
        "Positive"
        if item["predicted"] == 1
        else "Negative"
    )

    print("\n--------------------------------")
    print(f"Example {i + 1}")

    print("Actual    :", actual)
    print("Predicted :", predicted)

    print(
        "Probability:",
        f"{item['probability']:.4f}"
    )

    print(
        "Review:",
        item["text"][:500]
    )