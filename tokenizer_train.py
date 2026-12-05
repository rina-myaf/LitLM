
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


# Пути
TRAIN_FILE = Path("data/processed/final_dataset/train.txt")
OUTPUT_DIR = Path("data/tokenizer")
OUTPUT_FILE = OUTPUT_DIR / "tokenizer.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not TRAIN_FILE.exists():
    raise FileNotFoundError(
        f"Не найден обучающий корпус: {TRAIN_FILE}"
    )


# Специальные токены
special_tokens = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]",
    "[SCENE]",
    "[CONTINUE]",
    "[GENRE]",
    "[BOOK]",
    "[CHAPTER]",
]


# Создаём BPE
tokenizer = Tokenizer(
    BPE(unk_token="[UNK]")
)

# Обработка текста на уровне байтов
tokenizer.pre_tokenizer = ByteLevel(
    add_prefix_space=False
)

tokenizer.decoder = ByteLevelDecoder()


# Настройки обучения
trainer = BpeTrainer(
    vocab_size=8000,
    min_frequency=2,
    special_tokens=special_tokens,
    initial_alphabet=ByteLevel.alphabet(),
    show_progress=True,
)


print("=" * 50)
print("ОБУЧЕНИЕ BPE-ТОКЕНИЗАТОРА")
print("=" * 50)

print("Корпус:", TRAIN_FILE)
print("Размер корпуса:", f"{TRAIN_FILE.stat().st_size:,}", "байт")
print("Размер словаря: 8000")
print("Специальных токенов:", len(special_tokens))

# Обучаем исключительно на train
tokenizer.train(
    files=[str(TRAIN_FILE)],
    trainer=trainer
)

# Сохраняем
tokenizer.save(str(OUTPUT_FILE))


# Проверяем результат
print("\n" + "=" * 50)
print("ПРОВЕРКА ТОКЕНИЗАТОРА")
print("=" * 50)

samples = [
    "Вечер опускался на старый город.",
    "Он долго смотрел в окно и молчал.",
    "[SCENE] [GENRE] Меланхоличная проза.",
    "[CONTINUE] Продолжи этот текст.",
]

for sample in samples:
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded.ids)

    print("\nИсходный текст:", sample)
    print("Токены:", encoded.tokens)
    print("Количество токенов:", len(encoded.ids))
    print("Декодирование:", decoded)

print("\nРазмер словаря:", tokenizer.get_vocab_size())
print("Файл сохранён:", OUTPUT_FILE)
