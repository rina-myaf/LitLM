
import pandas as pd

from pathlib import Path

source = Path(
    "data/processed/ruheritage_audit/classification.csv"
)

df = pd.read_csv(source)

# Выбираем записи случайно, но воспроизводимо.
samples = []

for category, count in [
    ("fiction", 30),
    ("exclude", 40),
    ("separate", 50),
]:
    part = df[df["category"] == category]

    if len(part) > 0:
        samples.append(
            part.sample(
                n=min(count, len(part)),
                random_state=42
            )
        )

result = pd.concat(samples)

result = result[
    [
        "title",
        "author_original",
        "word_count",
        "category",
        "reason",
        "text_preview",
        "source_url",
    ]
]

output = Path(
    "data/processed/ruheritage_audit/review_sample.csv"
)

result.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)

print("Выборка создана:", output)
print("Всего записей:", len(result))
print(result["category"].value_counts())
