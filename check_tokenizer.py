
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file(
    "data/tokenizer/tokenizer.json"
)

print("Размер словаря:", tokenizer.get_vocab_size())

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

print("\nСпециальные токены:")

for token in special_tokens:
    token_id = tokenizer.token_to_id(token)
    print(token, "->", token_id)

print("\nПроверка полного декодирования:")

text = "[SCENE] [GENRE] Меланхоличная проза."

encoded = tokenizer.encode(text)

decoded = tokenizer.decode(
    encoded.ids,
    skip_special_tokens=False
)

print("Исходный текст:", text)
print("Восстановленный:", decoded)
print("Совпадают:", text == decoded)
