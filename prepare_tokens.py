
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


# Пути
DATA_DIR = Path("data/processed/final_dataset")
TOKENIZER_PATH = Path("data/tokenizer/tokenizer.json")
OUTPUT_DIR = Path("data/processed/tokenized")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 1_000_000
BATCH_SIZE = 100_000


tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

vocab_size = tokenizer.get_vocab_size()

print("=" * 55)
print("ПОДГОТОВКА ТОКЕНОВ")
print("=" * 55)
print("Размер словаря:", vocab_size)

if vocab_size > 65535:
    raise ValueError("Словарь слишком большой для uint16")


def tokenize_file(source_path, output_path):
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    total_tokens = 0
    min_id = vocab_size
    max_id = -1

    pending = ""

    with source_path.open(
        "r",
        encoding="utf-8"
    ) as source, output_path.open("wb") as output:

        while True:
            chunk = source.read(CHUNK_SIZE)

            if not chunk:
                break

            pending += chunk

            # Разрезаем только по границе строки,
            # чтобы не разрывать слова посреди текста.
            last_newline = pending.rfind("\n")

            if last_newline == -1:
                continue

            text_part = pending[:last_newline + 1]
            pending = pending[last_newline + 1:]

            encoded = tokenizer.encode(text_part)

            ids = np.asarray(
                encoded.ids,
                dtype=np.uint16
            )

            if len(ids):
                min_id = min(min_id, int(ids.min()))
                max_id = max(max_id, int(ids.max()))

                ids.tofile(output)
                total_tokens += len(ids)

            print(
                f"\rОбработано токенов: {total_tokens:,}",
                end=""
            )

        # Обрабатываем оставшийся фрагмент.
        if pending:
            encoded = tokenizer.encode(pending)

            ids = np.asarray(
                encoded.ids,
                dtype=np.uint16
            )

            if len(ids):
                min_id = min(min_id, int(ids.min()))
                max_id = max(max_id, int(ids.max()))

                ids.tofile(output)
                total_tokens += len(ids)

    print()

    file_size = output_path.stat().st_size

    print("Токенов:", f"{total_tokens:,}")
    print("Минимальный ID:", min_id)
    print("Максимальный ID:", max_id)
    print("Размер файла:", f"{file_size:,}", "байт")

    # Проверяем, что размер соответствует uint16.
    assert file_size == total_tokens * 2

    # Проверяем, что все ID находятся в словаре.
    assert min_id >= 0
    assert max_id < vocab_size

    return total_tokens


# TRAIN
print("\n" + "=" * 55)
print("TRAIN")
print("=" * 55)

train_count = tokenize_file(
    DATA_DIR / "train.txt",
    OUTPUT_DIR / "train.bin"
)


# VALIDATION
print("\n" + "=" * 55)
print("VALIDATION")
print("=" * 55)

validation_count = tokenize_file(
    DATA_DIR / "validation.txt",
    OUTPUT_DIR / "validation.bin"
)


# Сохраняем метаданные.
metadata = (
    f"vocab_size={vocab_size}\n"
    f"train_tokens={train_count}\n"
    f"validation_tokens={validation_count}\n"
    f"dtype=uint16\n"
)

(OUTPUT_DIR / "metadata.txt").write_text(
    metadata,
    encoding="utf-8"
)


print("\n" + "=" * 55)
print("ПОДГОТОВКА ЗАВЕРШЕНА")
print("=" * 55)

print("Всего токенов:", f"{train_count + validation_count:,}")
print("Файлы:", OUTPUT_DIR)
