
import torch

from tokenizers import Tokenizer

from config.model_config import ModelConfig
from model.language_model import LiteraryTransformer


# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load tokenizer
tokenizer = Tokenizer.from_file(
    "data/tokenizer/tokenizer.json"
)

# Configuration
config = ModelConfig()

# Important: use actual tokenizer vocabulary
config.vocab_size = tokenizer.get_vocab_size()

print("Device:", device)
print("Vocabulary:", config.vocab_size)

# Create model
model = LiteraryTransformer(config).to(device)

# Parameter count
parameters = sum(
    p.numel() for p in model.parameters()
)

print("Parameters:", f"{parameters:,}")

# Test input
text = "Артём открыл дверь и вошёл в комнату."

encoded = tokenizer.encode(text)

input_ids = torch.tensor(
    [encoded.ids],
    dtype=torch.long,
    device=device
)

# Forward pass
model.eval()

with torch.no_grad():
    logits, loss = model(input_ids)

print("Input shape:", input_ids.shape)
print("Output shape:", logits.shape)
print("Loss:", loss)

# Check output
assert logits.shape == (
    1,
    input_ids.shape[1],
    config.vocab_size
)

assert torch.isfinite(logits).all()

print("\nTRANSFORMER TEST: SUCCESS")
