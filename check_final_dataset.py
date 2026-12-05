
from pathlib import Path
import pandas as pd

folder = Path("data/processed/final_dataset")

train_path = folder / "train.txt"
val_path = folder / "validation.txt"
manifest_path = folder / "manifest.csv"

train = train_path.read_text(encoding="utf-8")
val = val_path.read_text(encoding="utf-8")

manifest = pd.read_csv(manifest_path)

print("=" * 50)
print("ПРОВЕРКА ФИНАЛЬНОГО КОРПУСА")
print("=" * 50)

print("Train:", len(train), "символов")
print("Validation:", len(val), "символов")

print("\nПустые файлы:")
print("Train:", not bool(train.strip()))
print("Validation:", not bool(val.strip()))

print("\nОшибочные символы:")
print("Train:", train.count("\ufffd"))
print("Validation:", val.count("\ufffd"))

print("\nПересечение групп:")

train_groups = set(
    manifest[manifest["split"] == "train"]["group_id"]
)

val_groups = set(
    manifest[manifest["split"] == "validation"]["group_id"]
)

intersection = train_groups & val_groups

print("Совпадающих групп:", len(intersection))

print("\nПересечение хешей:")

train_hashes = set(
    manifest[manifest["split"] == "train"]["text_hash"]
)

val_hashes = set(
    manifest[manifest["split"] == "validation"]["text_hash"]
)

print("Совпадающих текстов:", len(train_hashes & val_hashes))

print("\nРаспределение источников:")
print(pd.crosstab(manifest["source"], manifest["split"]))

print("\nПроверка завершена.")
