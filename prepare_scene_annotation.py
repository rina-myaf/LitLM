
import csv
import json
from pathlib import Path

CANDIDATES = Path("data/processed/scene_sft/candidates.jsonl")
PREVIOUS = Path("data/processed/scene_sft/annotation.csv")
OUTPUT = Path("data/processed/scene_sft/annotation_master.csv")

FIELDS = [
    "id", "author", "title",
    "category", "scene_type",
    "characters", "setting", "event", "mood", "text"
]

# Загружаем существующую разметку
annotated = {}

with PREVIOUS.open("r", encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        annotated[str(row["id"])] = row

result = []
seen = set()

# Проходим по всему корпусу кандидатов
with CANDIDATES.open("r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        item_id = str(item["id"])

        if item_id in seen:
            continue

        seen.add(item_id)

        # Сохраняем разметку, если она уже есть
        old = annotated.get(item_id, {})

        result.append({
            "id": item_id,
            "author": item["author"],
            "title": item["title"],
            "category": old.get("category", ""),
            "scene_type": old.get("scene_type", ""),
            "characters": old.get("characters", ""),
            "setting": old.get("setting", ""),
            "event": old.get("event", ""),
            "mood": old.get("mood", ""),
            "text": item["text"]
        })

with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(result)

print("=" * 55)
print("ОБЩАЯ ТАБЛИЦА СОЗДАНА")
print("=" * 55)
print(f"Всего фрагментов: {len(result)}")
print(f"Сохранено прежних разметок: {sum(bool(r['category']) for r in result)}")
print(f"Без разметки: {sum(not r['category'] for r in result)}")
print(f"Файл: {OUTPUT}")
