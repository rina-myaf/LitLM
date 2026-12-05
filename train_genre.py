
import json
import os
import time
import random
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from config.model_config import ModelConfig
from model.language_model import LiteraryTransformer
from training.scheduler import get_lr
from tokenizers import Tokenizer


# ============================================================
# CONFIG
# ============================================================

TRAIN_PATH = "data/processed/genre/train.jsonl"
VAL_PATH = "data/processed/genre/validation.jsonl"

BASE_CHECKPOINT = "checkpoints/best.pt"
OUTPUT_DIR = "checkpoints/genre"

TOKENIZER_PATH = "data/tokenizer/tokenizer.json"

MAX_STEPS = 1000
BATCH_SIZE = 4
GRAD_ACCUM = 4

LEARNING_RATE = 2e-5
MIN_LEARNING_RATE = 5e-6
WARMUP_STEPS = 50

EVAL_INTERVAL = 100
EVAL_BATCHES = 50
SAVE_INTERVAL = 100

SEQ_LEN = 512
SEED = 42

GENRES = [
    "психологическая проза",
    "социальная проза",
    "юмористическая проза",
    "философская проза",
    "историческая проза",
]


# ============================================================
# DATASET
# ============================================================

class GenreDataset(Dataset):

    def __init__(self, path):

        self.sequences = []
        self.genre_ids = []

        genre_to_id = {
            genre: i
            for i, genre in enumerate(GENRES)
        }

        with open(path, "r", encoding="utf-8") as f:

            for line in f:

                item = json.loads(line)

                ids = item["input_ids"]
                genre = item["genre"]

                if genre not in genre_to_id:
                    raise ValueError(
                        f"Неизвестный жанр: {genre}"
                    )

                if len(ids) < 2:
                    continue

                if len(ids) > SEQ_LEN:
                    raise ValueError(
                        f"Сегмент длиннее {SEQ_LEN}"
                    )

                self.sequences.append(
                    torch.tensor(ids, dtype=torch.long)
                )

                self.genre_ids.append(
                    genre_to_id[genre]
                )

        if not self.sequences:
            raise ValueError(f"Пустой датасет: {path}")

        print(
            f"Loaded {len(self.sequences)} segments: {path}"
        )

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return (
            self.sequences[index],
            self.genre_ids[index]
        )


# ============================================================
# COLLATE
# ============================================================

def make_collate_fn(pad_id):

    def collate(batch):

        batch_size = len(batch)

        x = torch.full(
            (batch_size, SEQ_LEN),
            pad_id,
            dtype=torch.long
        )

        y = torch.full(
            (batch_size, SEQ_LEN),
            -100,
            dtype=torch.long
        )

        genres = []

        for i, (ids, genre_id) in enumerate(batch):

            length = len(ids)

            x[i, :length] = ids

            # Следующий токен является целью.
            if length > 1:
                y[i, :length - 1] = ids[1:]

            genres.append(genre_id)

        return x, y, torch.tensor(genres)

    return collate


# ============================================================
# BALANCED SAMPLER
# ============================================================

def make_balanced_sampler(dataset):

    counts = Counter(dataset.genre_ids)

    print("\nGENRE SEGMENTS:")

    for i, genre in enumerate(GENRES):
        print(f"{genre}: {counts[i]}")

    weights = [
        1.0 / counts[genre_id]
        for genre_id in dataset.genre_ids
    ]

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=(
            MAX_STEPS
            * GRAD_ACCUM
            * BATCH_SIZE
        ),
        replacement=True,
    )

    return sampler


# ============================================================
# OPTIMIZER
# ============================================================

def get_optimizer(model):

    decay = []
    no_decay = []

    for name, param in model.named_parameters():

        if not param.requires_grad:
            continue

        if param.ndim >= 2:
            decay.append(param)
        else:
            no_decay.append(param)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": decay,
                "weight_decay": 0.1
            },
            {
                "params": no_decay,
                "weight_decay": 0.0
            },
        ],
        lr=LEARNING_RATE,
        betas=(0.9, 0.95),
    )

    return optimizer


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(model, loader, device):

    model.eval()

    losses = []

    for i, (x, y, _) in enumerate(loader):

        if i >= EVAL_BATCHES:
            break

        x = x.to(device)
        y = y.to(device)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda"),
        ):

            _, loss = model(x, y)

        losses.append(loss.item())

    model.train()

    return sum(losses) / len(losses)


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    step,
    best_val_loss
):

    os.makedirs(
        os.path.dirname(path),
        exist_ok=True
    )

    checkpoint = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "genre_training": True,
    }

    temp_path = path + ".tmp"

    torch.save(checkpoint, temp_path)
    os.replace(temp_path, path)


# ============================================================
# TRAINING
# ============================================================

def main():

    random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_bf16 = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    print("=" * 60)
    print("LITERARY TRANSFORMER — GENRE FINE-TUNING")
    print("=" * 60)

    print("Device:", device)
    print("BF16:", use_bf16)
    print("Steps:", MAX_STEPS)
    print("Batch:", BATCH_SIZE)
    print("Accumulation:", GRAD_ACCUM)
    print("Effective batch:", BATCH_SIZE * GRAD_ACCUM)
    print("Learning rate:", LEARNING_RATE)

    # Tokenizer
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

    pad_id = tokenizer.token_to_id("[PAD]")

    if pad_id is None:
        raise ValueError("[PAD] отсутствует в токенизаторе")

    # Datasets
    train_dataset = GenreDataset(TRAIN_PATH)
    val_dataset = GenreDataset(VAL_PATH)

    sampler = make_balanced_sampler(train_dataset)

    collate_fn = make_collate_fn(pad_id)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # Model
    model_config = ModelConfig()

    model = LiteraryTransformer(
        model_config
    ).to(device)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    # Load BASE MODEL
    if not os.path.exists(BASE_CHECKPOINT):
        raise FileNotFoundError(BASE_CHECKPOINT)

    checkpoint = torch.load(
        BASE_CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    print(
        "Loaded BASE checkpoint, step:",
        checkpoint.get("step", "unknown")
    )

    optimizer = get_optimizer(model)

    # Scheduler config
    class ScheduleConfig:
        max_steps = MAX_STEPS
        warmup_steps = WARMUP_STEPS
        learning_rate = LEARNING_RATE
        min_learning_rate = MIN_LEARNING_RATE

    schedule_config = ScheduleConfig()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    best_path = os.path.join(
        OUTPUT_DIR,
        "best.pt"
    )

    latest_path = os.path.join(
        OUTPUT_DIR,
        "latest.pt"
    )

    # Initial validation
    best_val_loss = float("inf")

    initial_loss = evaluate(
        model,
        val_loader,
        device
    )

    print(
        f"\nBASE MODEL validation loss: {initial_loss:.4f}"
    )

    best_val_loss = initial_loss

    save_checkpoint(
        best_path,
        model,
        optimizer,
        0,
        best_val_loss,
    )

    print("Initial genre checkpoint saved.")

    # Training
    train_iterator = iter(train_loader)

    optimizer.zero_grad(set_to_none=True)

    start_time = time.time()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    model.train()

    for step in range(MAX_STEPS):

        current_step = step + 1

        lr = get_lr(
            step,
            schedule_config
        )

        for group in optimizer.param_groups:
            group["lr"] = lr

        accumulated_loss = 0.0

        for micro_step in range(GRAD_ACCUM):

            try:
                x, y, _ = next(train_iterator)

            except StopIteration:
                train_iterator = iter(train_loader)
                x, y, _ = next(train_iterator)

            x = x.to(
                device,
                non_blocking=True
            )

            y = y.to(
                device,
                non_blocking=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):

                _, loss = model(x, y)

                loss = loss / GRAD_ACCUM

            loss.backward()

            accumulated_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        # Logging
        if current_step == 1 or current_step % 10 == 0:

            elapsed = time.time() - start_time

            print(
                f"Step {current_step:4d}/{MAX_STEPS} | "
                f"Loss: {accumulated_loss:.4f} | "
                f"LR: {lr:.8f} | "
                f"Grad: {grad_norm.item():.3f} | "
                f"Time: {elapsed:.1f}s"
            )

        # Validation
        if (
            current_step % EVAL_INTERVAL == 0
            or current_step == MAX_STEPS
        ):

            val_loss = evaluate(
                model,
                val_loader,
                device
            )

            print(
                f"\nVALIDATION step={current_step} "
                f"loss={val_loss:.4f}\n"
            )

            if val_loss < best_val_loss:

                best_val_loss = val_loss

                save_checkpoint(
                    best_path,
                    model,
                    optimizer,
                    current_step,
                    best_val_loss,
                )

                print("New best checkpoint saved.")

        # Latest
        if (
            current_step % SAVE_INTERVAL == 0
            or current_step == MAX_STEPS
        ):

            save_checkpoint(
                latest_path,
                model,
                optimizer,
                current_step,
                best_val_loss,
            )

            print("Latest checkpoint saved.")

    elapsed = time.time() - start_time

    print("\n" + "=" * 60)
    print("GENRE TRAINING FINISHED")
    print("=" * 60)

    print("Steps:", MAX_STEPS)
    print(f"Initial validation loss: {initial_loss:.4f}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Training time: {elapsed / 60:.1f} minutes")

    if device.type == "cuda":

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        print(f"Peak GPU memory: {peak_memory:.2f} GB")


if __name__ == "__main__":
    main()
