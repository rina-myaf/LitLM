
from pathlib import Path
import re

ROOT = Path("data/sonata_raw/all-chunks-separate-folders-all_books")

genres = [
    p for p in ROOT.iterdir()
    if p.is_dir() and p.name != "__MACOSX"
]

for genre in genres:
    print(f"\n{'=' * 70}\nЖАНР: {genre.name}\n{'=' * 70}")

    books = [p for p in genre.iterdir() if p.is_dir()]
    print(f"Папок первого уровня: {len(books)}")

    shown = 0

    for book in books:
        chunks = sorted(book.rglob("*.txt"))

        if not chunks:
            continue

        print(f"\nПапка: {book.relative_to(ROOT)}")
        print(f"Чанков: {len(chunks)}")

        for chunk in chunks[:3]:
            match = re.search(r"_chunk_(\d+)_words_(\d+)", chunk.name)
            print(
                f"  {chunk.name} | "
                f"номер={match.group(1) if match else '?'} | "
                f"слов={match.group(2) if match else '?'} | "
                f"байт={chunk.stat().st_size}"
            )

        shown += 1
        if shown >= 3:
            break
