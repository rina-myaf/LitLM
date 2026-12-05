
import json
from pathlib import Path

path = Path("data/processed/scene_sft/sample_20.jsonl")

with path.open("r", encoding="utf-8") as f:
    samples = [json.loads(line) for line in f]

for i, item in enumerate(samples, 1):
    print("\n" + "=" * 90)
    print(f"ФРАГМЕНТ {i}/20")
    print(f"Автор: {item['author']}")
    print(f"Книга: {item['title']}")
    print(f"Длина: {len(item['text'])} символов")
    print("-" * 90)
    print(item["text"])
