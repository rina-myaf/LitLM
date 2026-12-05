
from pathlib import Path

DATA_DIR = Path("data/raw")

files = list(DATA_DIR.rglob("*.txt"))

print(f"Найдено TXT-файлов: {len(files)}")

for path in files[:5]:
    print("\n" + "=" * 70)
    print(f"Файл: {path}")
    print("=" * 70)

    text = path.read_text(encoding="utf-8-sig", errors="replace")

    print(f"Символов: {len(text):,}")
    print("\nНачало текста:")
    print(text[:1500])
