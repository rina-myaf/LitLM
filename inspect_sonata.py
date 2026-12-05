
from pathlib import Path
from collections import Counter
import statistics

ROOT = Path("data/sonata_raw/all-chunks-separate-folders-all_books")

sizes = Counter()
genre_stats = {}

for genre_dir in ROOT.iterdir():
    if not genre_dir.is_dir() or genre_dir.name == "__MACOSX":
        continue

    genre_sizes = []
    count = 0

    for path in genre_dir.rglob("*.txt"):
        try:
            size = path.stat().st_size
        except OSError:
            continue

        sizes[size] += 1
        genre_sizes.append(size)
        count += 1

    if genre_sizes:
        genre_stats[genre_dir.name] = {
            "count": count,
            "median": statistics.median(genre_sizes),
            "under_500": sum(s < 500 for s in genre_sizes),
            "under_1000": sum(s < 1000 for s in genre_sizes),
            "over_1000": sum(s >= 1000 for s in genre_sizes),
        }

print("=" * 65)
print("SONATA: РАСПРЕДЕЛЕНИЕ РАЗМЕРОВ")
print("=" * 65)

total = sum(sizes.values())
print(f"Всего файлов: {total:,}")

for threshold in (100, 300, 500, 1000, 2000, 5000):
    amount = sum(count for size, count in sizes.items() if size < threshold)
    print(f"Меньше {threshold:5} байт: {amount:9,} ({amount / total * 100:.2f}%)")

print("\nПО ЖАНРАМ")
for genre, stats in genre_stats.items():
    print(f"\n{genre}")
    for key, value in stats.items():
        print(f"  {key}: {value:,}")
