
from pathlib import Path
from collections import Counter, defaultdict
import pyarrow.parquet as pq

DATA_DIR = Path("data/raw/ruheritage")

markers = {
    "править": "[ править ]",
    "содержание": "содержание",
    "википроекты": "википроекты",
    "примечания": "примечания",
    "библиография": "библиография",
    "источник": "источник",
    "категория": "категория:",
    "сканирование": "scan imwerden",
}

urls = Counter()
titles = Counter()
marker_counts = Counter()
samples = defaultdict(list)

total = 0

for file in sorted(DATA_DIR.glob("*.parquet")):
    parquet = pq.ParquetFile(file)

    for batch in parquet.iter_batches(batch_size=100):
        for row in batch.to_pylist():
            total += 1

            author = row.get("author") or "НЕ УКАЗАН"
            title = row.get("title") or "БЕЗ НАЗВАНИЯ"
            text = row.get("text") or ""
            url = row.get("source_url") or ""
            words = row.get("word_count") or 0

            titles[title.strip().lower()] += 1

            if url:
                urls[url.strip()] += 1

            lower_text = text.lower()

            for name, marker in markers.items():
                if marker in lower_text:
                    marker_counts[name] += 1

            # Примеры разной длины
            if words < 100 and len(samples["short"]) < 10:
                samples["short"].append((author, title, words, text[:500]))

            if 1000 <= words < 5000 and len(samples["medium"]) < 10:
                samples["medium"].append((author, title, words, text[:500]))

            if words >= 5000 and len(samples["long"]) < 10:
                samples["long"].append((author, title, words, text[:500]))

print("ВСЕГО ЗАПИСЕЙ:", total)

print("\nДУБЛИ")
print("Повторяющихся URL:", sum(v > 1 for v in urls.values()))
print("Повторяющихся названий:", sum(v > 1 for v in titles.values()))

print("\nМАРКЕРЫ В ТЕКСТАХ")
for name, count in marker_counts.most_common():
    print(f"{name}: {count}")

for category, records in samples.items():
    print(f"\nПРИМЕРЫ: {category.upper()}")

    for author, title, words, text in records:
        print("-" * 50)
        print("Автор:", author)
        print("Название:", title)
        print("Слов:", words)
        print("Текст:", text.replace("\n", " "))

