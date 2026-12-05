
import json
import random
import re
from pathlib import Path

SOURCE_DIR = Path("data/raw/prose")
OUTPUT_DIR = Path("data/processed/scene_sft")

MIN_CHARS = 700
TARGET_CHARS = 1300
MAX_CHARS = 1800
SAMPLE_SIZE = 20
SEED = 42


def split_long_paragraph(paragraph):
    """Разделяет длинный абзац по границам предложений."""
    sentences = re.split(r'(?<=[.!?…])\s+', paragraph.strip())

    chunks = []
    current = ""

    for sentence in sentences:
        if not sentence:
            continue

        candidate = (current + " " + sentence).strip()

        if len(candidate) > MAX_CHARS and current:
            chunks.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks


def extract_text(path):
    text = path.read_text(encoding="utf-8-sig")

    # Убираем служебную часть до первого раздела.
    match = re.search(r'\[CHAPTER\].*?\n', text, flags=re.DOTALL)

    if not match:
        return None

    return text[match.end():].strip()


def make_chunks(text):
    paragraphs = [
        p.strip()
        for p in re.split(r'\n\s*\n', text)
        if p.strip()
    ]

    result = []
    current = ""

    for paragraph in paragraphs:
        parts = (
            split_long_paragraph(paragraph)
            if len(paragraph) > MAX_CHARS
            else [paragraph]
        )

        for part in parts:
            candidate = (current + "\n\n" + part).strip()

            if len(candidate) > MAX_CHARS and current:
                if len(current) >= MIN_CHARS:
                    result.append(current)

                current = part
            else:
                current = candidate

            if len(current) >= TARGET_CHARS:
                result.append(current)
                current = ""

    if len(current) >= MIN_CHARS:
        result.append(current)

    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    candidates = []
    files = sorted(SOURCE_DIR.rglob("*.txt"))

    for path in files:
        text = extract_text(path)

        if not text:
            print(f"Пропуск: {path}")
            continue

        chunks = make_chunks(text)

        for index, chunk in enumerate(chunks):
            candidates.append({
                "id": len(candidates),
                "author": path.parent.name,
                "title": path.stem,
                "source": str(path),
                "chunk_index": index,
                "text": chunk,
                "genre": "",
                "characters": "",
                "setting": "",
                "event": "",
                "mood": ""
            })

    random.seed(SEED)
    sample = random.sample(
        candidates,
        min(SAMPLE_SIZE, len(candidates))
    )

    all_path = OUTPUT_DIR / "candidates.jsonl"
    sample_path = OUTPUT_DIR / "sample_20.jsonl"

    with all_path.open("w", encoding="utf-8") as f:
        for item in candidates:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with sample_path.open("w", encoding="utf-8") as f:
        for item in sample:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("=" * 60)
    print("ИЗВЛЕЧЕНИЕ ФРАГМЕНТОВ ЗАВЕРШЕНО")
    print("=" * 60)
    print(f"Книг обработано: {len(files)}")
    print(f"Всего фрагментов: {len(candidates)}")
    print(f"Выборка: {len(sample)}")
    print(f"Все фрагменты: {all_path}")
    print(f"Выборка: {sample_path}")

    if candidates:
        lengths = [len(x["text"]) for x in candidates]
        print(f"Средняя длина: {sum(lengths) // len(lengths)}")
        print(f"Минимальная длина: {min(lengths)}")
        print(f"Максимальная длина: {max(lengths)}")


if __name__ == "__main__":
    main()
