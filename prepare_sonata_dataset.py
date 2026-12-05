
import json
import hashlib
import random
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path("data/sonata_raw/all-chunks-separate-folders-all_books")
OUTPUT = Path("data/processed/sonata")

VAL_RATIO = 0.05
MIN_BYTES = 500
SEED = 42

GENRES = [
    "Action",
    "Adventures",
    "Children_s book",
    "Classic",
    "Detective",
    "Fantastic",
    "Fantasy",
    "Modern prose",
    "Non-fiction",
    "Novels,stories",
    "Romance novel",
]


def get_book_id(path):
    # Идентификатор книги берём из имени файла,
    # удаляя номер чанка и количество слов.
    name = path.stem
    marker = "_chunk_"

    if marker in name:
        return name.split(marker)[0]

    return name


def main():
    random.seed(SEED)

    if not ROOT.exists():
        raise FileNotFoundError(f"Dataset not found: {ROOT}")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    records = []
    seen_hashes = set()

    stats = Counter()
    genre_stats = defaultdict(Counter)

    print("Scanning SONATA dataset...")

    for genre in GENRES:
        genre_dir = ROOT / genre

        if not genre_dir.exists():
            print(f"WARNING: missing genre: {genre}")
            continue

        for path in genre_dir.rglob("*.txt"):
            stats["found"] += 1
            genre_stats[genre]["found"] += 1

            try:
                raw = path.read_bytes()

                if len(raw) < MIN_BYTES:
                    stats["too_small"] += 1
                    genre_stats[genre]["too_small"] += 1
                    continue

                text = raw.decode("utf-8")
                text = text.replace("\ufeff", "").strip()

                if not text:
                    stats["empty"] += 1
                    continue

                digest = hashlib.sha256(
                    text.encode("utf-8")
                ).hexdigest()

                if digest in seen_hashes:
                    stats["duplicates"] += 1
                    genre_stats[genre]["duplicates"] += 1
                    continue

                seen_hashes.add(digest)

                relative = path.relative_to(genre_dir)

                # Папка книги определяется относительно жанра.
                # Для обычной структуры это первая папка,
                # содержащая чанки книги.
                book_id = get_book_id(path)

                # Учитываем подкатегорию, чтобы одинаковые
                # ID из разных подкатегорий не смешивались.
                parent_parts = relative.parts[:-1]

                if len(parent_parts) >= 2:
                    book_key = "/".join(parent_parts)
                elif len(parent_parts) == 1:
                    book_key = parent_parts[0] + "/" + book_id
                else:
                    book_key = book_id

                records.append({
                    "genre": genre,
                    "book_id": book_key,
                    "text": text,
                    "source": str(relative),
                })

                stats["accepted"] += 1
                genre_stats[genre]["accepted"] += 1

            except UnicodeDecodeError:
                stats["bad_encoding"] += 1
                genre_stats[genre]["bad_encoding"] += 1

            except OSError:
                stats["read_errors"] += 1
                genre_stats[genre]["read_errors"] += 1

        print(f"Finished: {genre}")

    # Разделяем книги, а не чанки.
    books_by_genre = defaultdict(set)

    for record in records:
        books_by_genre[record["genre"]].add(record["book_id"])

    validation_books = set()

    for genre, books in books_by_genre.items():
        book_list = sorted(books)
        random.shuffle(book_list)

        val_count = max(1, round(len(book_list) * VAL_RATIO)) if len(book_list) > 1 else 0

        for book_id in book_list[:val_count]:
            validation_books.add((genre, book_id))

    train_records = []
    val_records = []

    for record in records:
        key = (record["genre"], record["book_id"])

        if key in validation_books:
            val_records.append(record)
        else:
            train_records.append(record)

    random.shuffle(train_records)
    random.shuffle(val_records)

    def save_jsonl(path, data):
        with path.open("w", encoding="utf-8") as file:
            for record in data:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

    save_jsonl(OUTPUT / "train.jsonl", train_records)
    save_jsonl(OUTPUT / "val.jsonl", val_records)

    report = {
        "total": dict(stats),
        "genres": {
            genre: dict(values)
            for genre, values in genre_stats.items()
        },
        "train_chunks": len(train_records),
        "val_chunks": len(val_records),
        "train_books": sum(
            len(books - {
                book_id for g, book_id in validation_books if g == genre
            })
            for genre, books in books_by_genre.items()
        ),
        "validation_books": len(validation_books),
    }

    with (OUTPUT / "stats.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print("\n" + "=" * 65)
    print("SONATA PREPARATION COMPLETE")
    print("=" * 65)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nOutput: {OUTPUT}")


if __name__ == "__main__":
    main()
