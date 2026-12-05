
import os
import json
import time
import random
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tokenizers import Tokenizer

from config.model_config import ModelConfig
from model.language_model import LiteraryTransformer
from training.scheduler import get_lr


# ============================================================
# CONFIG
# ============================================================

ROOT = Path("data/sonata_raw/all-chunks-separate-folders-all_books")
WORK = Path("data/processed/sonata_training")
OUTPUT_DIR = Path("checkpoints/sonata")

BASE_CHECKPOINT = Path("checkpoints/best.pt")
TOKENIZER_PATH = Path("data/tokenizer/tokenizer.json")

GENRES = [
    "Action",
    "Adventures",
    "Children_s book",
    "Classic",
    "Detective",
    "Fantastic",
    "Fantasy",
    "Modern prose",
    "Non-fiction",
    "Novels,stories",
    "Romance novel",
]

SEQ_LEN = 512
STRIDE = 448
MIN_BYTES = 500
VAL_RATIO = 0.05

MAX_STEPS = 30000
BATCH_SIZE = 4
GRAD_ACCUM = 4

LEARNING_RATE = 2e-5
MIN_LEARNING_RATE = 5e-6
WARMUP_STEPS = 500

EVAL_INTERVAL = 500
EVAL_BATCHES = 50
SAVE_INTERVAL = 500

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


# ============================================================
# BOOK IDENTIFICATION
# ============================================================

def get_book_id(path):
    name = path.stem

    if "_chunk_" in name:
        return name.split("_chunk_")[0]

    return name


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_dataset():

    print("\n" + "=" * 65)
    print("SONATA DATA PREPARATION")
    print("=" * 65)

    if not ROOT.exists():
        raise FileNotFoundError(ROOT)

    WORK.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    pad_id = tokenizer.token_to_id("[PAD]")
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")

    if pad_id is None:
        raise ValueError("[PAD] missing")

    if bos_id is None or eos_id is None:
        raise ValueError("[BOS] or [EOS] missing")

    # Сначала собираем список книг.
    book_genres = defaultdict(set)
    paths = []

    for genre_id, genre in enumerate(GENRES):

        folder = ROOT / genre

        if not folder.exists():
            raise FileNotFoundError(folder)

        for path in folder.rglob("*.txt"):

            if path.stat().st_size < MIN_BYTES:
                continue

            book_id = get_book_id(path)

            book_genres[book_id].add(genre_id)

            paths.append((
                path,
                genre_id,
                book_id,
            ))

        print(f"Found: {genre}")

    print(f"\nFiles to process: {len(paths)}")
    print(f"Unique book IDs: {len(book_genres)}")

    # Разделяем книги глобально, чтобы одна книга
    # не оказалась одновременно в train и validation.
    all_books = sorted(book_genres)

    random.shuffle(all_books)

    val_count = max(
        1,
        round(len(all_books) * VAL_RATIO)
    )

    val_books = set(all_books[:val_count])

    print(f"Train books: {len(all_books) - val_count}")
    print(f"Validation books: {val_count}")

    # Удаляем старые бинарные файлы только в рабочей папке.
    for name in [
        "train_tokens.bin",
        "train_genres.bin",
        "val_tokens.bin",
        "val_genres.bin",
    ]:
        target = WORK / name

        if target.exists():
            target.unlink()

    stats = Counter()
    genre_stats = defaultdict(Counter)

    seen = set()

    train_count = 0
    val_count_actual = 0

    train_genre_counts = Counter()
    val_genre_counts = Counter()

    train_token_path = WORK / "train_tokens.bin"
    train_genre_path = WORK / "train_genres.bin"

    val_token_path = WORK / "val_tokens.bin"
    val_genre_path = WORK / "val_genres.bin"

    def save_sequence(token_file, genre_file, ids, genre_id):

        nonlocal train_count, val_count_actual

        sequence = np.full(
            SEQ_LEN,
            pad_id,
            dtype=np.uint16
        )

        sequence[:len(ids)] = ids

        sequence.tofile(token_file)
        genre_file.write(bytes([genre_id]))

    with (
        open(train_token_path, "wb") as train_tokens,
        open(train_genre_path, "wb") as train_genres,
        open(val_token_path, "wb") as val_tokens,
        open(val_genre_path, "wb") as val_genres,
    ):

        for index, (path, genre_id, book_id) in enumerate(paths):

            try:
                raw = path.read_bytes()

                if len(raw) < MIN_BYTES:
                    stats["too_small"] += 1
                    continue

                text = raw.decode("utf-8")
                text = text.replace("\ufeff", "").strip()

                if not text:
                    stats["empty"] += 1
                    continue

                digest = hashlib.sha256(
                    text.encode("utf-8")
                ).digest()

                # Удаляем повторы только внутри сочетания
                # жанр + книга. Между жанрами сохраняем.
                key = (genre_id, book_id, digest)

                if key in seen:
                    stats["duplicates"] += 1
                    continue

                seen.add(key)

                prefix = f"[GENRE] {GENRES[genre_id]}\n"

                ids = tokenizer.encode(
                    prefix + text
                ).ids

                ids = [bos_id] + ids + [eos_id]

                if len(ids) < 3:
                    stats["short"] += 1
                    continue

                # Нарезаем длинные тексты на окна.
                windows = []

                if len(ids) <= SEQ_LEN:
                    windows.append(ids)

                else:
                    for start in range(
                        0,
                        len(ids) - 1,
                        STRIDE
                    ):
                        window = ids[
                            start:start + SEQ_LEN
                        ]

                        if len(window) >= 3:
                            windows.append(window)

                        if start + SEQ_LEN >= len(ids):
                            break

                is_validation = book_id in val_books

                token_file = (
                    val_tokens if is_validation
                    else train_tokens
                )

                genre_file = (
                    val_genres if is_validation
                    else train_genres
                )

                for window in windows:

                    save_sequence(
                        token_file,
                        genre_file,
                        window,
                        genre_id,
                    )

                    if is_validation:
                        val_count_actual += 1
                        val_genre_counts[genre_id] += 1
                    else:
                        train_count += 1
                        train_genre_counts[genre_id] += 1

                stats["accepted_chunks"] += 1
                genre_stats[GENRES[genre_id]]["chunks"] += 1

            except UnicodeDecodeError:
                stats["bad_encoding"] += 1

            except OSError as error:
                stats["read_errors"] += 1
                print(f"Read error: {path}: {error}")

            if (index + 1) % 50000 == 0:
                print(
                    f"Processed {index + 1}/{len(paths)} | "
                    f"Sequences: {train_count + val_count_actual}"
                )

    if train_count == 0 or val_count_actual == 0:
        raise RuntimeError("Train or validation dataset is empty")

    report = {
        "files_scanned": len(paths),
        "unique_books": len(all_books),
        "train_books": len(all_books) - len(val_books),
        "validation_books": len(val_books),
        "train_sequences": train_count,
        "validation_sequences": val_count_actual,
        "train_genres": {
            GENRES[k]: v for k, v in train_genre_counts.items()
        },
        "validation_genres": {
            GENRES[k]: v for k, v in val_genre_counts.items()
        },
        "preparation_stats": dict(stats),
    }

    with open(WORK / "stats.json", "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print("\nPREPARATION COMPLETE")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    return train_count, val_count_actual, pad_id


# ============================================================
# DATASET
# ============================================================

class BinaryDataset(Dataset):

    def __init__(self, token_path, genre_path, count):

        self.count = count

        self.tokens = np.memmap(
            token_path,
            dtype=np.uint16,
            mode="r",
            shape=(count, SEQ_LEN),
        )

        self.genres = np.memmap(
            genre_path,
            dtype=np.uint8,
            mode="r",
            shape=(count,),
        )

    def __len__(self):
        return self.count

    def __getitem__(self, index):

        # Копируем данные, чтобы избежать проблем
        # с read-only numpy memmap.
        ids = torch.tensor(
            self.tokens[index].astype(np.int64),
            dtype=torch.long,
        )

        genre = int(self.genres[index])

        return ids, genre


# ============================================================
# COLLATE
# ============================================================

def make_collate_fn(pad_id):

    def collate(batch):

        x = torch.stack([
            item[0] for item in batch
        ])

        y = torch.full_like(x, -100)

        y[:, :-1] = x[:, 1:]

        # Не обучаемся предсказывать PAD.
        y[y == pad_id] = -100

        return x, y

    return collate


# ============================================================
# SAMPLER
# ============================================================

def make_balanced_sampler(dataset):

    counts = Counter(
        int(value)
        for value in dataset.genres
    )

    print("\nTRAIN GENRE DISTRIBUTION:")

    for genre_id, genre in enumerate(GENRES):
        print(
            f"{genre:20} : {counts[genre_id]}"
        )

    weights = [
        1.0 / counts[int(genre_id)]
        for genre_id in dataset.genres
    ]

    return WeightedRandomSampler(
        weights,
        num_samples=(
            MAX_STEPS * GRAD_ACCUM * BATCH_SIZE
        ),
        replacement=True,
    )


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

    return torch.optim.AdamW(
        [
            {
                "params": decay,
                "weight_decay": 0.1,
            },
            {
                "params": no_decay,
                "weight_decay": 0.0,
            },
        ],
        lr=LEARNING_RATE,
        betas=(0.9, 0.95),
    )


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    step,
    best_val_loss,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "sonata_training": True,
        "genres": GENRES,
    }

    temp = Path(str(path) + ".tmp")

    torch.save(checkpoint, temp)
    os.replace(temp, path)


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(model, loader, device, use_bf16):

    model.eval()

    losses = []

    for index, (x, y) in enumerate(loader):

        if index >= EVAL_BATCHES:
            break

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):
            _, loss = model(x, y)

        if torch.isfinite(loss):
            losses.append(loss.item())

    model.train()

    if not losses:
        raise RuntimeError("Validation produced no finite losses")

    return sum(losses) / len(losses)


# ============================================================
# TRAINING
# ============================================================

def train(train_count, val_count, pad_id):

    print("\n" + "=" * 65)
    print("SONATA TRAINING")
    print("=" * 65)

    if not BASE_CHECKPOINT.exists():
        raise FileNotFoundError(BASE_CHECKPOINT)

    set_seed()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_bf16 = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    print("Device:", device)
    print("BF16:", use_bf16)
    print("Steps:", MAX_STEPS)
    print("Batch:", BATCH_SIZE)
    print("Accumulation:", GRAD_ACCUM)
    print("Effective batch:", BATCH_SIZE * GRAD_ACCUM)

    train_dataset = BinaryDataset(
        WORK / "train_tokens.bin",
        WORK / "train_genres.bin",
        train_count,
    )

    val_dataset = BinaryDataset(
        WORK / "val_tokens.bin",
        WORK / "val_genres.bin",
        val_count,
    )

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
        pin_memory=(device.type == "cuda"),
    )

    model = LiteraryTransformer(
        ModelConfig()
    ).to(device)

    checkpoint = torch.load(
        BASE_CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    print(
        "Loaded baseline checkpoint:",
        checkpoint.get("step", "unknown"),
    )

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters()),
    )

    optimizer = get_optimizer(model)

    class ScheduleConfig:
        max_steps = MAX_STEPS
        warmup_steps = WARMUP_STEPS
        learning_rate = LEARNING_RATE
        min_learning_rate = MIN_LEARNING_RATE

    schedule_config = ScheduleConfig()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_path = OUTPUT_DIR / "best.pt"
    latest_path = OUTPUT_DIR / "latest.pt"

    initial_loss = evaluate(
        model,
        val_loader,
        device,
        use_bf16,
    )

    best_val_loss = initial_loss

    print(
        f"\nInitial validation loss: {initial_loss:.4f}"
    )

    save_checkpoint(
        best_path,
        model,
        optimizer,
        0,
        best_val_loss,
    )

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
            schedule_config,
        )

        for group in optimizer.param_groups:
            group["lr"] = lr

        accumulated_loss = 0.0

        for micro_step in range(GRAD_ACCUM):

            try:
                x, y = next(train_iterator)

            except StopIteration:
                train_iterator = iter(train_loader)
                x, y = next(train_iterator)

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                _, loss = model(x, y)
                loss = loss / GRAD_ACCUM

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at step {current_step}"
                )

            loss.backward()

            accumulated_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0,
        )

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if current_step == 1 or current_step % 10 == 0:

            elapsed = time.time() - start_time

            print(
                f"Step {current_step:5d}/{MAX_STEPS} | "
                f"Loss: {accumulated_loss:.4f} | "
                f"LR: {lr:.8f} | "
                f"Grad: {grad_norm.item():.3f} | "
                f"Time: {elapsed / 60:.1f} min",
                flush=True,
            )

        if (
            current_step % EVAL_INTERVAL == 0
            or current_step == MAX_STEPS
        ):

            val_loss = evaluate(
                model,
                val_loader,
                device,
                use_bf16,
            )

            print(
                f"\nVALIDATION step={current_step} "
                f"loss={val_loss:.4f}",
                flush=True,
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

    print("\n" + "=" * 65)
    print("SONATA TRAINING FINISHED")
    print("=" * 65)

    print("Steps:", MAX_STEPS)
    print(f"Initial validation loss: {initial_loss:.4f}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Training time: {elapsed / 60:.1f} minutes")

    if device.type == "cuda":

        peak = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        print(f"Peak VRAM: {peak:.2f} GB")


# ============================================================
# MAIN
# ============================================================

def main():

    total_start = time.time()

    print("=" * 65)
    print("LITERARY NN — SONATA PIPELINE")
    print("=" * 65)

    train_count, val_count, pad_id = prepare_dataset()

    train(
        train_count,
        val_count,
        pad_id,
    )

    print(
        f"\nTOTAL PIPELINE TIME: "
        f"{(time.time() - total_start) / 60:.1f} minutes"
    )


if __name__ == "__main__":
    main()
