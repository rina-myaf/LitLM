
from pathlib import Path
import hashlib
import random
import pyarrow.parquet as pq

DATA_DIR = Path("data/raw/ruheritage")

seen = set()
records = []

for file in sorted(DATA_DIR.glob("*.parquet")):
    parquet = pq.ParquetFile(file)

    for batch in parquet.iter_batches(batch_size=100):
        for row in batch.to_pylist():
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
                "title": row.get("title") or "",
                "author": row.get("author") or "",
                "words": len(content.split()),
                "url": row.get("source_url") or "",
                "text": content
            })

random.seed(42)
sample = random.sample(records, min(40, len(records)))

for i, r in enumerate(sample, 1):
    print("\n" + "=" * 70)
    print(f"ЗАПИСЬ {i}")
    print("Название:", r["title"])
    print("Автор из исходных данных:", r["author"])
    print("Количество слов:", r["words"])
    print("URL:", r["url"])
    print("Начало текста:")
    print(r["text"][:600].replace("\n", " "))
