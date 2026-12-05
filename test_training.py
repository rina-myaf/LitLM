
import torch
from tokenizers import Tokenizer

from config.model_config import ModelConfig
from model.language_model import LiteraryTransformer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = Tokenizer.from_file(
    "data/tokenizer/tokenizer.json"
)

config = ModelConfig()
config.vocab_size = tokenizer.get_vocab_size()

model = LiteraryTransformer(config).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=config.learning_rate,
    weight_decay=config.weight_decay
)

text = (
    "Артём открыл дверь и вошёл в комнату. "
    "Саша сидел у окна и смотрел на улицу."
)

ids = tokenizer.encode(text).ids

if len(ids) < 3:
    raise ValueError("Not enough tokens for training")

input_ids = torch.tensor(
    [ids[:-1]], dtype=torch.long, device=device
)

targets = torch.tensor(
    [ids[1:]], dtype=torch.long, device=device
)

model.train()

optimizer.zero_grad()

logits, loss = model(input_ids, targets)

loss.backward()

torch.nn.utils.clip_grad_norm_(
    model.parameters(), config.max_grad_norm
)

optimizer.step()

print("Initial training step completed")
print("Loss:", loss.item())
print("GPU:", torch.cuda.get_device_name(0))
print("TRAINING TEST: SUCCESS")
