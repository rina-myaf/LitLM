
import os
import re
import random

import numpy as np
from tokenizers import Tokenizer


# Settings
SEQ_LEN = 512
STRIDE = 384
MIN_CHUNK_LEN = 128
SEED = 42

TOKENIZER_PATH = "data/tokenizer/tokenizer.json"

TRAIN_TEXT = "data/processed/final_dataset/train.txt"
VAL_TEXT = "data/processed/final_dataset/validation.txt"

OUTPUT_DIR = "data/processed/sft"


def read_books(path):
    """Split corpus into separate book sections."""

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    books = re.split(r"(?=\[BOOK\])", text)

    return [book.strip() for book in books if book.strip()]


def make_examples(books, tokenizer, continue_id, rng):
    inputs = []
    targets = []
    masks = []

    for book_index, book in enumerate(books):
        token_ids = tokenizer.encode(book).ids

        if len(token_ids) < MIN_CHUNK_LEN:
            continue

        # Create overlapping text windows.
        for start in range(0, len(token_ids), STRIDE):
            chunk = token_ids[start:start + SEQ_LEN]

            if len(chunk) < MIN_CHUNK_LEN:
                continue

            # Randomly choose how much text the model sees.
            split = int(len(chunk) * rng.uniform(0.55, 0.70))

            if split < 64 or len(chunk) - split < 64:
                continue

            # [CONTINUE] + prompt + expected continuation.
            sequence = [continue_id] + chunk

            # Model receives 512 tokens and predicts the next 512.
            x = sequence[:-1]
            y = sequence[1:]

            # Loss is calculated only on the continuation.
            mask = [0] * split + [1] * (len(y) - split)

            # Padding.
            padding = SEQ_LEN - len(x)

            x += [0] * padding
            y += [0] * padding
            mask += [0] * padding

            inputs.append(x)
            targets.append(y)
            masks.append(mask)

        if (book_index + 1) % 25 == 0:
            print(
                f"Processed books: {book_index + 1}/{len(books)}"
            )

    return (
        np.asarray(inputs, dtype=np.uint16),
        np.asarray(targets, dtype=np.uint16),
        np.asarray(masks, dtype=np.uint8),
    )


def save_split(name, data):
    x, y, mask = data

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    x.tofile(os.path.join(OUTPUT_DIR, f"{name}_inputs.bin"))
    y.tofile(os.path.join(OUTPUT_DIR, f"{name}_targets.bin"))
    mask.tofile(os.path.join(OUTPUT_DIR, f"{name}_masks.bin"))

    print(f"\n{name.upper()}:")
    print("Examples:", len(x))
    print("Input shape:", x.shape)
    print("Target shape:", y.shape)
    print("Mask shape:", mask.shape)
    print("Tokens used for loss:", int(mask.sum()))


def main():
    rng = random.Random(SEED)

    print("=" * 55)
    print("BUILDING CONTINUATION DATASET")
    print("=" * 55)

    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

    continue_id = tokenizer.token_to_id("[CONTINUE]")

    if continue_id is None:
        raise ValueError("[CONTINUE] token not found in tokenizer")

    print("CONTINUE token ID:", continue_id)

    print("\nReading training corpus...")
    train_books = read_books(TRAIN_TEXT)

    print("Training books:", len(train_books))

    print("\nBuilding training examples...")
    train_data = make_examples(
        train_books,
        tokenizer,
        continue_id,
        rng,
    )

    print("\nReading validation corpus...")
    val_books = read_books(VAL_TEXT)

    print("Validation books:", len(val_books))

    print("\nBuilding validation examples...")
    val_data = make_examples(
        val_books,
        tokenizer,
        continue_id,
        rng,
    )

    save_split("train", train_data)
    save_split("validation", val_data)

    print("\n" + "=" * 55)
    print("SFT DATASET CREATED")
    print("=" * 55)

    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
