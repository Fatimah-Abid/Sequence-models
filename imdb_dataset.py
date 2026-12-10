import torch
from torch.utils.data import Dataset, DataLoader

from utils import encode_text, pad_sequence


class IMDBDataset(Dataset):

    def __init__(self, dataset, vocab, max_length=200):

        self.dataset = dataset
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):

        text = self.dataset[index]["text"]
        label = self.dataset[index]["label"]

        encoded = encode_text(
            text,
            self.vocab
        )

        padded = pad_sequence(
            encoded,
            self.max_length
        )

        return (
            torch.tensor(padded, dtype=torch.long),
            torch.tensor(label, dtype=torch.float32)
        )


def create_dataloaders(
    train_dataset,
    test_dataset,
    vocab,
    batch_size=64,
    max_length=200
):

    train_data = IMDBDataset(
        train_dataset,
        vocab,
        max_length
    )

    test_data = IMDBDataset(
        test_dataset,
        vocab,
        max_length
    )

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, test_loader