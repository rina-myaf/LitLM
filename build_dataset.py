
import re
import csv
import random
import hashlib
from pathlib import Path
from collections import defaultdict

import pandas as pd


# =========================
# НАСТРОЙКИ
# =========================

TARGET_CHARS = 47_500_000
VALIDATION_PERCENT = 5
RANDOM_SEED = 42

RUSLIT_DIR = Path("data/raw/prose")
RUHERITAGE_DIR = Path("data/raw/ruheritage")

OUTPUT_DIR = Path("data/processed/final_dataset")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Исключаем только очевидные справочные заглушки.
# Маркеры [ править ] сами по себе не являются причиной исключения.
REFERENCE_TITLE_PATTERNS = [
    r"^библиография\b",
    r"^список литературы\b",
    r"^указатель\b",
    r"^категория:",
    r"^служебная страница\b",
    r"^список произведений\b",
]


def safe_string(value):
    if value is None or pd.isna(value):
        return ""
    return str(value)


def sha256_text(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def should_skip(title, text):
    if not text.strip():
        return True

    title_lower = title.strip().lower()

    for pattern in REFERENCE_TITLE_PATTERNS:
        if re.search(pattern, title_lower):
            return True

    return False


def make_group_id(source, title, path=None):
    """
    Главы одного произведения должны попасть
    в одну выборку, а не разделиться между train и validation.
    """

    if source == "RusLit":
        return "ruslit:" + str(path)

    # Например:
    # Анна Каренина/Часть VII/Глава XII
    # превращается в одну группу: Анна Каренина.
    base_title = title.split("/")[0].strip().lower()

    base_title = re.sub(
        r"\s+версия\s+\d+$",
        "",
        base_title
    )

    base_title = re.sub(r"\s+", " ", base_title)

    return "ruheritage:" + base_title


def get_split(group_id):
    value = int(
        hashlib.sha256(
            group_id.encode("utf-8")
        ).hexdigest()[:8],
        16
    ) % 100

    if value < VALIDATION_PERCENT:
        return "validation"

    return "train"


def main():
    random.seed(RANDOM_SEED)

    records = []
    seen_hashes = set()

    ruslit_chars = 0
    duplicate_count = 0

    # =========================
    # 1. ЗАГРУЖАЕМ RUSLIT
    # =========================

    print("=" * 55)
    print("ЭТАП 1. ЗАГРУЗКА RUSLIT")
    print("=" * 55)

    ruslit_files = sorted(
        RUSLIT_DIR.rglob("*.txt")
    )

    if not ruslit_files:
        print("Не найдены TXT-файлы в:", RUSLIT_DIR)
        return

    for file_path in ruslit_files:
        try:
            text = file_path.read_text(
                encoding="utf-8"
            )
        except UnicodeDecodeError:
            print("Ошибка кодировки:", file_path)
            continue

        if not text.strip():
            continue

        text_hash = sha256_text(text)

        if text_hash in seen_hashes:
            duplicate_count += 1
            continue

        seen_hashes.add(text_hash)

        relative_path = str(
            file_path.relative_to(RUSLIT_DIR)
        )

        title = file_path.stem

        records.append({
            "source": "RusLit",
            "title": title,
            "author_original": "",
            "source_url": "",
            "text": text,
            "char_count": len(text),
            "word_count": len(text.split()),
            "text_hash": text_hash,
            "group_id": make_group_id(
                "RusLit",
                title,
                relative_path
            ),
            "source_file": relative_path,
            "row_idx": -1,
        })

        ruslit_chars += len(text)

    print("Файлов RusLit:", len(ruslit_files))
    print("Символов RusLit:", f"{ruslit_chars:,}")

    # =========================
    # 2. АНАЛИЗИРУЕМ RUHERITAGE
    # =========================

    print("\n" + "=" * 55)
    print("ЭТАП 2. АНАЛИЗ RUHERITAGE")
    print("=" * 55)

    parquet_files = sorted(
        RUHERITAGE_DIR.glob("*.parquet")
    )

    if not parquet_files:
        print("Parquet-файлы не найдены!")
        return

    candidates = []

    for file_path in parquet_files:
        print("Проверка:", file_path.name)

        df = pd.read_parquet(file_path)

        for row_idx, (_, row) in enumerate(df.iterrows()):
            title = safe_string(row.get("title"))
            author = safe_string(row.get("author"))
            text = safe_string(row.get("text"))
            url = safe_string(row.get("source_url"))

            if should_skip(title, text):
                continue

            text_hash = sha256_text(text)

            if text_hash in seen_hashes:
                duplicate_count += 1
                continue

            seen_hashes.add(text_hash)

            candidates.append({
                "source": "RuHeritage",
                "title": title,
                "author_original": author,
                "source_url": url,
                "text_hash": text_hash,
                "char_count": len(text),
                "word_count": len(text.split()),
                "source_file": file_path.name,
                "row_idx": row_idx,
                "group_id": make_group_id(
                    "RuHeritage",
                    title
                ),
            })

        del df

    print("\nКандидатов RuHeritage:", len(candidates))

    # =========================
    # 3. ДОБИРАЕМ НУЖНЫЙ ОБЪЁМ
    # =========================

    print("\n" + "=" * 55)
    print("ЭТАП 3. ОТБОР ТЕКСТОВ")
    print("=" * 55)

    remaining = TARGET_CHARS - ruslit_chars

    if remaining <= 0:
        print("RusLit уже достиг целевого объёма.")
        selected = []
    else:
        random.shuffle(candidates)

        selected = []
        rejected_for_size = []

        selected_chars = 0

        for candidate in candidates:
            length = candidate["char_count"]

            if length <= remaining - selected_chars:
                selected.append(candidate)
                selected_chars += length

            else:
                rejected_for_size.append(candidate)

            if selected_chars >= remaining:
                break

        # Если осталось немного места, выбираем один
        # ближайший по размеру текст, если он улучшает итог.
        leftover = remaining - selected_chars

        if leftover > 0:
            fitting = [
                item for item in rejected_for_size
                if item["char_count"] > leftover
                and item["char_count"] < leftover * 2
            ]

            if fitting:
                best = min(
                    fitting,
                    key=lambda item: item["char_count"]
                )

                selected.append(best)
                selected_chars += best["char_count"]

    print("Выбрано текстов RuHeritage:", len(selected))
    print("Добавлено символов:", f"{sum(x['char_count'] for x in selected):,}")

    # =========================
    # 4. ЧИТАЕМ ТОЛЬКО ВЫБРАННЫЕ ТЕКСТЫ
    # =========================

    print("\n" + "=" * 55)
    print("ЭТАП 4. ЗАГРУЗКА ВЫБРАННЫХ ТЕКСТОВ")
    print("=" * 55)

    selected_by_file = defaultdict(list)

    for item in selected:
        selected_by_file[item["source_file"]].append(item)

    for file_name, items in selected_by_file.items():
        file_path = RUHERITAGE_DIR / file_name

        df = pd.read_parquet(file_path)

        for item in items:
            row = df.iloc[item["row_idx"]]
            item["text"] = safe_string(row["text"])

        del df

        print("Загружено:", file_name)

    records.extend(selected)

    # =========================
    # 5. ДЕЛИМ НА TRAIN / VALIDATION
    # =========================

    print("\n" + "=" * 55)
    print("ЭТАП 5. РАЗДЕЛЕНИЕ ДАННЫХ")
    print("=" * 55)

    for record in records:
        record["split"] = get_split(
            record["group_id"]
        )

    train_records = [
        item for item in records
        if item["split"] == "train"
    ]

    validation_records = [
        item for item in records
        if item["split"] == "validation"
    ]

    random.shuffle(train_records)
    random.shuffle(validation_records)

    # =========================
    # 6. ЗАПИСЫВАЕМ КОРПУС
    # =========================

    def write_corpus(items, output_path):
        with output_path.open(
            "w",
            encoding="utf-8",
            newline="\n"
        ) as file:
            for item in items:
                text = item["text"].strip()

                if item["source"] == "RuHeritage":
                    text = (
                        "[BOOK]\n"
                        f"Название: {item['title']}\n\n"
                        f"{text}"
                    )

                file.write(text)
                file.write("\n\n")

    write_corpus(
        train_records,
        OUTPUT_DIR / "train.txt"
    )

    write_corpus(
        validation_records,
        OUTPUT_DIR / "validation.txt"
    )

    # =========================
    # 7. СОХРАНЯЕМ МАНИФЕСТ
    # =========================

    manifest_fields = [
        "source",
        "title",
        "author_original",
        "source_url",
        "char_count",
        "word_count",
        "text_hash",
        "group_id",
        "split",
        "source_file",
    ]

    with (OUTPUT_DIR / "manifest.csv").open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=manifest_fields
        )

        writer.writeheader()

        for item in records:
            writer.writerow({
                key: item.get(key, "")
                for key in manifest_fields
            })

    # =========================
    # 8. СТАТИСТИКА
    # =========================

    train_chars = sum(
        item["char_count"]
        for item in train_records
    )

    validation_chars = sum(
        item["char_count"]
        for item in validation_records
    )

    total_chars = train_chars + validation_chars

    stats = [
        "РЕЗУЛЬТАТ СБОРКИ ДАТАСЕТА",
        "=" * 45,
        f"RusLit: {ruslit_chars:,} символов",
        f"RuHeritage: {total_chars - ruslit_chars:,} символов",
        f"Всего: {total_chars:,} символов",
        f"Дубликатов пропущено: {duplicate_count}",
        "",
        f"Train: {train_chars:,} символов",
        f"Validation: {validation_chars:,} символов",
        "",
        f"Произведений/записей всего: {len(records)}",
        f"Train записей: {len(train_records)}",
        f"Validation записей: {len(validation_records)}",
    ]

    stats_text = "\n".join(stats)

    (OUTPUT_DIR / "stats.txt").write_text(
        stats_text,
        encoding="utf-8"
    )

    print("\n" + "=" * 55)
    print(stats_text)
    print("=" * 55)

    print("\nФайлы сохранены в:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
