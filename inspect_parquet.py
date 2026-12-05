
from pathlib import Path
import pyarrow.parquet as pq

DATA_DIR = Path("data/raw/ruheritage")
files = sorted(DATA_DIR.glob("*.parquet"))

print(f"Найдено Parquet-файлов: {len(files)}")

for file in files:
    print("\n" + "=" * 60)
    print("ФАЙЛ:", file.name)

    parquet = pq.ParquetFile(file)

    print("Количество записей:", parquet.metadata.num_rows)
    print("\nСТРУКТУРА:")
    print(parquet.schema)

    table = parquet.read_row_group(0)
    sample = table.slice(0, 3).to_pylist()

    print("\nПРИМЕРЫ ЗАПИСЕЙ:")

    for row in sample:
        for key, value in row.items():
            if isinstance(value, str):
                value = value[:250].replace("\n", " ")
            print(f"{key}: {value}")
        print("-" * 30)
