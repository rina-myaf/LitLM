
import csv
import json
import random
from pathlib import Path

CANDIDATES = Path("data/processed/scene_sft/candidates.jsonl")
PREVIOUS = Path("data/processed/scene_sft/annotation.csv")
OUTPUT = Path("data/processed/scene_sft/annotation_batch_2.csv")

BATCH_SIZE = 40
SEED = 123

# Собираем ID уже размеченных записей
with PREVIOUS.open("r", encoding="utf-8-sig", newline="") as f:
    previous_ids = {
        row["id"] for row in csv.DictReader(f)
    }

# Загружаем кандидатов, которых ещё не размечали
candidates = []

with CANDIDATES.open("r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        if str(item["id"]) not in previous_ids:
            candidates.append(item)

if not candidates:
    raise RuntimeError("Нет новых кандидатов для разметки")

random.seed(SEED)
batch = random.sample(candidates, min(BATCH_SIZE, len(candidates)))

fields = [
    "id", "author", "title",
    "category", "scene_type",
    "characters", "setting", "event", "mood", "text"
]

with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for item in batch:
        writer.writerow({
            "id": item["id"],
            "author": item["author"],
            "title": item["title"],
            "category": "",
            "scene_type": "",
            "characters": "",
            "setting": "",
            "event": "",
            "mood": "",
            "text": item["text"]
        })

print("=" * 55)
print("ВТОРАЯ ВЫБОРКА СОЗДАНА")
print("=" * 55)
print(f"Новых кандидатов: {len(batch)}")
print(f"Файл: {OUTPUT}")
