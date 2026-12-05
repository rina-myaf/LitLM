
from pathlib import Path
from collections import defaultdict
import hashlib
import pyarrow.parquet as pq

DATA_DIR = Path("data/raw/ruheritage")

by_url = defaultdict(list)
by_text = defaultdict(list)

for file in sorted(DATA_DIR.glob("*.parquet")):
    parquet = pq.ParquetFile(file)

    for batch in parquet.iter_batches(batch_size=100):
        for row in batch.to_pylist():
            title = row.get("title") or ""
            author = row.get("author") or ""
            text = row.get("text") or ""
            url = row.get("source_url") or ""

            if not text.strip():
                continue

            text_hash = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

            record = {
                "title": title,
                "author": author,
                "words": row.get("word_count", 0),
                "file": file.name,
            }

            if url:
                by_url[url.strip()].append(record)

            by_text[text_hash].append(record)


url_duplicates = {
    k: v for k, v in by_url.items() if len(v) > 1
}

text_duplicates = {
    k: v for k, v in by_text.items() if len(v) > 1
}

print("ГРУППЫ С ПОВТОРНЫМИ URL:", len(url_duplicates))
print("ГРУППЫ С ОДИНАКОВЫМ ТЕКСТОМ:", len(text_duplicates))

print("\nПРИМЕРЫ ОДИНАКОВЫХ ТЕКСТОВ:")

for records in list(text_duplicates.values())[:15]:
    print("-" * 60)

    for r in records:
        print(
            f"{r['title']} | {r['author']} | "
            f"{r['words']} слов | {r['file']}"
        )
