
import json
import random
import re
from pathlib import Path
from collections import Counter

from tokenizers import Tokenizer


SOURCE_DIR = Path("data/genre_raw/prose")
OUTPUT_DIR = Path("data/processed/genre")
TOKENIZER_PATH = Path("data/tokenizer/tokenizer.json")

SEED = 42
TRAIN_RATIO = 0.9
MAX_SEQ_LEN = 512
SPLIT_TRIALS = 3000

GENRES = {
    "психологическая проза",
    "социальная проза",
    "юмористическая проза",
    "философская проза",
    "историческая проза",
}


def read_book(path):
    text = path.read_text(encoding="utf-8-sig")

    genre_match = re.search(
        r"\[GENRE\]\s*(.*?)\s*\[BOOK\]",
        text,
        re.S
    )

    if not genre_match:
        raise ValueError(f"Нет жанра: {path}")

    genre = genre_match.group(1).strip().lower()

    if genre not in GENRES:
        raise ValueError(f"Неизвестный жанр: {genre}")

    # Удаляем жанровый и книжный заголовки,
    # сохраняя первый маркер главы.
    text = re.sub(
        r"^\s*\[GENRE\].*?\[CHAPTER\]",
        "[CHAPTER]",
        text,
        count=1,
        flags=re.S
    )

    return genre, text.strip()


def split_by_tokens(books, ratio, rng):
    """
    Подбирает validation-произведения так,
    чтобы их суммарный объём был близок к заданной доле.
    Произведения не разрезаются между выборками.
    """

    target = sum(b["token_count"] for b in books) * (1 - ratio)

    best_val = None
    best_error = float("inf")

    for _ in range(SPLIT_TRIALS):
        shuffled = books.copy()
        rng.shuffle(shuffled)

        val = []
        current_tokens = 0

        for book in shuffled:
            # Оставляем хотя бы одно произведение для train.
            if len(val) >= len(shuffled) - 1:
                break

            new_total = current_tokens + book["token_count"]

            if abs(new_total - target) < abs(current_tokens - target):
                val.append(book)
                current_tokens = new_total

        if not val:
            val = [
                min(
                    books,
                    key=lambda b: abs(b["token_count"] - target)
                )
            ]
            current_tokens = val[0]["token_count"]

        error = abs(current_tokens - target)

        if error < best_error:
            best_error = error
            best_val = val

    val_paths = {b["path"] for b in best_val}

    train = [b for b in books if b["path"] not in val_paths]
    val = [b for b in books if b["path"] in val_paths]

    return train, val


def make_segments(books, tokenizer):
    segments = []

    for book in books:
        prefix = f"[GENRE] {book['genre']}\n"

        prefix_ids = tokenizer.encode(
            prefix,
            add_special_tokens=False
        ).ids

        content_ids = tokenizer.encode(
            book["text"],
            add_special_tokens=False
        ).ids

        available = MAX_SEQ_LEN - len(prefix_ids)

        if available <= 0:
            raise ValueError("Префикс длиннее контекста")

        for start in range(0, len(content_ids), available):
            chunk = content_ids[start:start + available]

            segments.append({
                "input_ids": prefix_ids + chunk,
                "genre": book["genre"],
            })

    return segments


def save_jsonl(path, data):
    with path.open("w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    rng = random.Random(SEED)

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(SOURCE_DIR)

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    files = sorted(SOURCE_DIR.rglob("*.txt"))
    print(f"Найдено файлов: {len(files)}")

    books_by_genre = {genre: [] for genre in GENRES}

    # Читаем и токенизируем произведения.
    for path in files:
        genre, text = read_book(path)

        if not text:
            continue

        prefix_ids = tokenizer.encode(
            f"[GENRE] {genre}\n",
            add_special_tokens=False
        ).ids

        content_ids = tokenizer.encode(
            text,
            add_special_tokens=False
        ).ids

        if not content_ids:
            continue

        books_by_genre[genre].append({
            "path": str(path),
            "genre": genre,
            "text": text,
            "token_count": len(content_ids),
        })

    train_books = []
    val_books = []

    print("\nРАЗДЕЛЕНИЕ ПО ЖАНРАМ И ТОКЕНАМ")

    for genre in sorted(GENRES):
        books = books_by_genre[genre]

        if len(books) < 2:
            raise ValueError(
                f"Недостаточно произведений для разделения: {genre}"
            )

        train, val = split_by_tokens(
            books,
            TRAIN_RATIO,
            rng
        )

        train_books.extend(train)
        val_books.extend(val)

        total = sum(b["token_count"] for b in books)
        val_tokens = sum(b["token_count"] for b in val)

        print(
            f"{genre}: "
            f"train={len(train)}, "
            f"val={len(val)}, "
            f"validation={val_tokens / total:.1%} токенов"
        )

    # Сегментируем только после разделения произведений.
    train_segments = make_segments(train_books, tokenizer)
    val_segments = make_segments(val_books, tokenizer)

    rng.shuffle(train_segments)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_jsonl(OUTPUT_DIR / "train.jsonl", train_segments)
    save_jsonl(OUTPUT_DIR / "validation.jsonl", val_segments)

    train_counts = Counter(s["genre"] for s in train_segments)
    val_counts = Counter(s["genre"] for s in val_segments)

    train_tokens = sum(
        len(s["input_ids"]) for s in train_segments
    )
    val_tokens = sum(
        len(s["input_ids"]) for s in val_segments
    )

    metadata = {
        "seed": SEED,
        "max_seq_len": MAX_SEQ_LEN,
        "train_books": len(train_books),
        "validation_books": len(val_books),
        "train_segments": len(train_segments),
        "validation_segments": len(val_segments),
        "train_tokens": train_tokens,
        "validation_tokens": val_tokens,
        "train_genres": dict(train_counts),
        "validation_genres": dict(val_counts),
    }

    with (OUTPUT_DIR / "metadata.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 55)
    print("ЖАНРОВЫЙ ДАТАСЕТ СОЗДАН")
    print("=" * 55)

    print(f"Train: {len(train_books)} произведений")
    print(f"Validation: {len(val_books)} произведений")
    print(f"Train segments: {len(train_segments)}")
    print(f"Validation segments: {len(val_segments)}")
    print(f"Train tokens: {train_tokens:,}")
    print(f"Validation tokens: {val_tokens:,}")
    print(
        f"Доля validation: "
        f"{val_tokens / (train_tokens + val_tokens):.1%}"
    )

    print("\nСегменты train:")
    print(train_counts)

    print("\nСегменты validation:")
    print(val_counts)

    print(f"\nРезультат: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
