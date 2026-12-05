
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq

DATA_DIR = Path("data/raw/ruheritage")
files = sorted(DATA_DIR.glob("*.parquet"))

total_records = 0
total_words = 0
total_chars = 0

all_authors = Counter()
all_lengths = Counter()

short_records = []
suspicious_records = []
empty_records = []

for file in files:
    parquet = pq.ParquetFile(file)

    file_records = 0
    file_words = 0
    file_chars = 0
    authors = Counter()

    for batch in parquet.iter_batches(batch_size=100):
        for row in batch.to_pylist():
            file_records += 1

            author = row.get("author") or "НЕ УКАЗАН"
            title = row.get("title") or "БЕЗ НАЗВАНИЯ"
            text = row.get("text") or ""
            word_count = row.get("word_count") or 0

            authors[author] += 1
            all_authors[author] += 1

            file_words += word_count
            file_chars += len(text)

            total_records += 1
            total_words += word_count
            total_chars += len(text)

            all_lengths["до 100 слов"] += word_count < 100
            all_lengths["100–499 слов"] += 100 <= word_count < 500
            all_lengths["500–999 слов"] += 500 <= word_count < 1000
            all_lengths["1000–4999 слов"] += 1000 <= word_count < 5000
            all_lengths["5000+ слов"] += word_count >= 5000

            if not text.strip():
                empty_records.append((file.name, title))

            if word_count < 500:
                short_records.append(
                    (word_count, author, title, file.name)
                )

            # Проверяем записи, где автор в поле и в заголовке
            # явно могут не совпадать.
            if author.lower() not in title.lower():
                suspicious_records.append(
                    (author, title, file.name)
                )

    print(f"\n{file.name}")
    print("Записей:", file_records)
    print("Слов:", file_words)
    print("Символов:", file_chars)
    print("Разных значений author:", len(authors))
    print("Самые частые author:", authors.most_common(5))

print("\n" + "=" * 60)
print("ОБЩАЯ СТАТИСТИКА")
print("=" * 60)

print("Всего записей:", total_records)
print("Всего слов:", f"{total_words:,}")
print("Всего символов:", f"{total_chars:,}")

print("\nРАСПРЕДЕЛЕНИЕ ПО ДЛИНЕ")
for category, count in all_lengths.items():
    print(f"{category}: {count}")

print("\nТОП-20 ЗНАЧЕНИЙ ПОЛЯ AUTHOR")
for author, count in all_authors.most_common(20):
    print(f"{author}: {count}")

print("\nКОРОТКИЕ ЗАПИСИ — первые 30")
for record in sorted(short_records)[:30]:
    print(record)

print("\nПОДОЗРИТЕЛЬНЫЕ СОВПАДЕНИЯ АВТОРА И НАЗВАНИЯ — первые 30")
for record in suspicious_records[:30]:
    print(record)

print("\nПУСТЫЕ ТЕКСТЫ:", len(empty_records))
for record in empty_records[:10]:
    print(record)
