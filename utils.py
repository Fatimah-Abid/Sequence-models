import re
from collections import Counter

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def tokenize(text):
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)

    return text.split()


def build_vocab(dataset, max_vocab_size=20000):
    counter = Counter()

    for text in dataset["text"]:
        tokens = tokenize(text)
        counter.update(tokens)

    vocab = {
        PAD_TOKEN: 0,
        UNK_TOKEN: 1
    }

    most_common = counter.most_common(
        max_vocab_size - 2
    )

    for word, _ in most_common:
        vocab[word] = len(vocab)

    return vocab


def encode_text(text, vocab):
    tokens = tokenize(text)

    return [
        vocab.get(token, vocab[UNK_TOKEN])
        for token in tokens
    ]


def pad_sequence(sequence, max_length=200):
    if len(sequence) > max_length:
        return sequence[:max_length]

    return sequence + [0] * (
        max_length - len(sequence)
    )