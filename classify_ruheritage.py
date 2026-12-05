
import re
import csv
import hashlib
from pathlib import Path

import pandas as pd


SOURCE_DIR = Path("data/raw/ruheritage")
OUTPUT_DIR = Path("data/processed/ruheritage_audit")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Точные дубликаты будем учитывать только один раз.
seen_hashes = set()

# Маркеры страниц, которые часто означают справочный мусор.
EXCLUDE_PATTERNS = [
    r"^см\.\s*также",
    r"энциклопедические статьи",
    r"википроекты\s+данные",
    r"оглавление\s*\[?\s*править",
    r"список произведений",
]

# Признаки справочной или библиографической страницы.
REFERENCE_PATTERNS = [
    r"библиография",
    r"список литературы",
    r"материалы для .*обзора",
    r"содержание\s*\[?\s*править",
    r"внешние ссылки",
    r"примечания\s*$",
]

# Признаки публицистики и критики.
SEPARATE_PATTERNS = [
    r"рецензия",
    r"литературная критика",
    r"литературный дневник",
    r"публицистика",
    r"новые книги",
    r"обзор жизни и сочинений",
    r"переписка",
    r"письмо к ",
    r"письмо ",
    r"записки ",
    r"воспоминания",
    r"биография",
    r"жизнь и переписка",
    r"исторический обзор",
]

# Типичные признаки художественного текста.
FICTION_PATTERNS = [
    r"рассказ",
    r"повесть",
    r"роман",
    r"сказка",
    r"поэма",
    r"стихотворение",
    r"пьеса",
    r"трагедия",
    r"комедия",
    r"драма",
]


def clean_preview(text):
    text = str(text or "")
    text = re.sub(r"\[\s*править\s*\]", " ", text, flags=re.I)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def classify(title, text, word_count):
    title = str(title or "").lower()
    text = clean_preview(text)
    preview = text[:2500].lower()

    # Слишком короткие страницы часто являются заглушками,
    # но короткие стихи не исключаем автоматически.
    if not text:
        return "exclude", "empty_text"

    # Явные страницы-указатели.
    if any(re.search(p, preview, re.I) for p in EXCLUDE_PATTERNS):
        return "exclude", "reference_page_marker"

    # Страницы с преимущественно библиографическим содержанием.
    if word_count < 100 and any(
        re.search(p, preview, re.I) for p in REFERENCE_PATTERNS
    ):
        return "exclude", "short_reference"

    # По названию выявляем явно справочные материалы.
    if any(re.search(p, title, re.I) for p in REFERENCE_PATTERNS):
        return "separate", "reference_or_criticism"

    # Письма, мемуары и публицистика.
    if any(re.search(p, title, re.I) for p in SEPARATE_PATTERNS):
        return "separate", "letter_memoir_or_publicism"

    # Явные признаки литературного произведения.
    if any(re.search(p, title, re.I) for p in FICTION_PATTERNS):
        return "fiction", "literary_title_marker"

    # Страницы с очень маленьким количеством слов
    # отправляем на проверку, а не удаляем.
    if word_count < 50:
        return "separate", "very_short_manual_check"

    # Остальные записи пока не классифицируем уверенно.
    return "separate", "uncertain_manual_check"


def main():
    files = sorted(SOURCE_DIR.glob("*.parquet"))

    if not files:
        print("Parquet-файлы не найдены!")
        return

    results = []

    total_rows = 0
    duplicate_rows = 0

    print(f"Найдено файлов: {len(files)}")

    for file_path in files:
        print(f"\nОбработка: {file_path.name}")

        df = pd.read_parquet(file_path)

        for _, row in df.iterrows():
            total_rows += 1

            title = str(row.get("title", "") or "")
            author = str(row.get("author", "") or "")
            text = str(row.get("text", "") or "")
            url = str(row.get("source_url", "") or "")

            text_hash = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

            if text_hash in seen_hashes:
                duplicate_rows += 1
                continue

            seen_hashes.add(text_hash)

            word_count = len(text.split())

            category, reason = classify(
                title,
                text,
                word_count
            )

            results.append({
                "title": title,
                "author_original": author,
                "word_count": word_count,
                "category": category,
                "reason": reason,
                "source_url": url,
                "source_file": file_path.name,
                "text_hash": text_hash,
                "text_preview": clean_preview(text)[:700],
            })

    result_df = pd.DataFrame(results)

    output_file = OUTPUT_DIR / "classification.csv"

    result_df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 55)
    print("РЕЗУЛЬТАТЫ КЛАССИФИКАЦИИ")
    print("=" * 55)

    print(f"Всего записей: {total_rows}")
    print(f"Точных дубликатов пропущено: {duplicate_rows}")
    print(f"Уникальных записей: {len(result_df)}")

    print("\nКатегории:")

    print(
        result_df["category"]
        .value_counts()
        .to_string()
    )

    print("\nПричины:")

    print(
        result_df["reason"]
        .value_counts()
        .to_string()
    )

    print(f"\nCSV сохранён: {output_file}")


if __name__ == "__main__":
    main()
