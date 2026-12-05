
from pathlib import Path
import hashlib
import pyarrow.parquet as pq

DATA_DIR = Path("data/raw/ruheritage")

seen = set()
records = []

for file in sorted(DATA_DIR.glob("*.parquet")):
    parquet = pq.ParquetFile(file)

    for batch in parquet.iter_batches(batch_size=100):
        for row in batch.to_pylist():
            title = row.get("title") or ""
            author = row.get("author") or ""
            content = row.get("text") or ""

            if not content.strip():
                continue

            digest = hashlib.sha256(
                content.encode("utf-8")
            ).hexdigest()

            if digest in seen:
                continue

            seen.add(digest)

            records.append({
                "title": title,
                "author": author,
                "words": len(content.split()),
                "text": content
            })

# Признаки явно посторонних материалов
markers = [
    "[ править ]",
    "википроекты",
    "википедия",
    "содержание",
    "библиография",
    "список литературы",
    "категория:",
]

print("УНИКАЛЬНЫХ ТЕКСТОВ:", len(records))

print("\nРАСПРЕДЕЛЕНИЕ ПО ОБЪЁМУ")

ranges = {
    "До 100 слов": 0,
    "100–499 слов": 0,
    "500–999 слов": 0,
    "1000–4999 слов": 0,
    "5000+ слов": 0,
}

for r in records:
    n = r["words"]

    if n < 100:
        ranges["До 100 слов"] += 1
    elif n < 500:
        ranges["100–499 слов"] += 1
    elif n < 1000:
        ranges["500–999 слов"] += 1
    elif n < 5000:
        ranges["1000–4999 слов"] += 1
    else:
        ranges["5000+ слов"] += 1

for name, count in ranges.items():
    print(f"{name}: {count}")

print("\nПРИМЕРЫ УНИКАЛЬНЫХ ТЕКСТОВ")

for r in records[:30]:
    text = r["text"].replace("\n", " ")

    print("-" * 60)
    print("Название:", r["title"])
    print("Автор из исходных данных:", r["author"])
    print("Слов:", r["words"])
    print("Маркеры:", [
        m for m in markers if m in r["text"].lower()
    ])
    print("Начало:", text[:350])
