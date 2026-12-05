
import hashlib
from pathlib import Path
from collections import defaultdict

ROOT = Path("data/sonata_raw/all-chunks-separate-folders-all_books")

GENRES = [
    "Action", "Adventures", "Children_s book", "Classic",
    "Detective", "Fantastic", "Fantasy", "Modern prose",
    "Non-fiction", "Novels,stories", "Romance novel",
]

hash_paths = defaultdict(list)

for genre in GENRES:
    folder = ROOT / genre

    for path in folder.rglob("*.txt"):
        try:
            raw = path.read_bytes()

            if len(raw) < 500:
                continue

            content = raw.decode("utf-8").replace("\ufeff", "").strip()

            if not content:
                continue

            digest = hashlib.sha256(
                content.encode("utf-8")
            ).hexdigest()

            hash_paths[digest].append((genre, path))

        except (UnicodeDecodeError, OSError):
            continue

cross = [
    (digest, entries)
    for digest, entries in hash_paths.items()
    if len({genre for genre, _ in entries}) > 1
]

print(f"Cross-genre groups: {len(cross)}")
print("\nEXAMPLES:\n")

for digest, entries in cross[:20]:
    print("=" * 70)
    print("HASH:", digest[:16])

    for genre, path in entries:
        print(f"Genre: {genre}")
        print(f"File:  {path.relative_to(ROOT)}")

    print()
