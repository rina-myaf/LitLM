
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path("data/sonata_raw/all-chunks-separate-folders-all_books")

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

hash_genres = defaultdict(set)
hash_counts = Counter()

print("Auditing duplicate distribution...")

for genre in GENRES:
    folder = ROOT / genre

    for path in folder.rglob("*.txt"):
        try:
            raw = path.read_bytes()

            if len(raw) < 500:
                continue

            text = raw.decode("utf-8").replace("\ufeff", "").strip()

            if not text:
                continue

            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

            hash_genres[digest].add(genre)
            hash_counts[digest] += 1

        except (UnicodeDecodeError, OSError):
            continue

cross_genre = {
    digest: genres
    for digest, genres in hash_genres.items()
    if len(genres) > 1
}

within_genre_repeats = sum(
    count - 1
    for digest, count in hash_counts.items()
    if len(hash_genres[digest]) == 1
)

print("\n" + "=" * 60)
print("DUPLICATE AUDIT")
print("=" * 60)

print(f"Unique text hashes: {len(hash_genres)}")
print(f"Hashes repeated across genres: {len(cross_genre)}")
print(f"Repeated copies within one genre: {within_genre_repeats}")

pairs = Counter()

for genres in cross_genre.values():
    names = sorted(genres)

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs[(names[i], names[j])] += 1

print("\nCross-genre pairs:")

for (a, b), count in pairs.most_common(30):
    print(f"{a:20} | {b:20} | {count}")

print("\nDone.")
