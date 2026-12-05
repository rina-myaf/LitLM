
import os
import time
import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config.model_config import ModelConfig
from model.language_model import LiteraryTransformer
from training.sft_dataset import SFTDataset


# ==========================================
# SFT CONFIG
# ==========================================

class SFTConfig:
    dataset_dir = "data/processed/sft"

    base_checkpoint = "checkpoints/best.pt"
    checkpoint_dir = "checkpoints/sft"

    seq_len = 512
    batch_size = 4
    gradient_accumulation_steps = 4

    max_steps = 2000
    warmup_steps = 100

    learning_rate = 3e-5
    min_learning_rate = 3e-6

    weight_decay = 0.1
    max_grad_norm = 1.0

    eval_interval = 250
    save_interval = 500

    num_workers = 0


# ==========================================
# OPTIMIZER
# ==========================================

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
            {"params": decay, "weight_decay": SFTConfig.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=SFTConfig.learning_rate,
        betas=(0.9, 0.95),
    )


# ==========================================
# LEARNING RATE
# ==========================================

def get_sft_lr(step):
    if step < SFTConfig.warmup_steps:
        return SFTConfig.learning_rate * (
            (step + 1) / SFTConfig.warmup_steps
        )

    decay_steps = SFTConfig.max_steps - SFTConfig.warmup_steps

    progress = (
        (step - SFTConfig.warmup_steps) / decay_steps
    )

    progress = min(max(progress, 0.0), 1.0)

    cosine = 0.5 * (1 + math.cos(math.pi * progress))

    return (
        SFTConfig.min_learning_rate
        + cosine * (
            SFTConfig.learning_rate
            - SFTConfig.min_learning_rate
        )
    )


# ==========================================
# MASKED LOSS
# ==========================================

def calculate_masked_loss(model, x, y, mask):
    logits, _ = model(x)

    batch_size, seq_len, vocab_size = logits.shape

    token_losses = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        y.reshape(-1),
        reduction="none",
    )

    token_losses = token_losses.view(batch_size, seq_len)

    loss = (token_losses * mask).sum() / mask.sum().clamp_min(1)

    return loss


# ==========================================
# EVALUATION
# ==========================================

@torch.no_grad()
def evaluate(model, loader, device, use_bf16):
    model.eval()

    total_loss = 0.0
    total_tokens = 0.0

    for x, y, mask in loader:
        x = x.to(device)
        y = y.to(device)
        mask = mask.to(device)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):
            logits, _ = model(x)

            batch_size, seq_len, vocab_size = logits.shape

            losses = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                y.reshape(-1),
                reduction="none",
            ).view(batch_size, seq_len)

            total_loss += (losses * mask).sum().item()
            total_tokens += mask.sum().item()

    model.train()

    return total_loss / max(total_tokens, 1)


# ==========================================
# CHECKPOINT
# ==========================================

def save_checkpoint(
    path,
    model,
    optimizer,
    step,
    best_val_loss,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
    }

    temp_path = path + ".tmp"

    torch.save(checkpoint, temp_path)
    os.replace(temp_path, path)


# ==========================================
# MAIN
# ==========================================

def main():
    config = SFTConfig()
    model_config = ModelConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_bf16 = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    print("=" * 60)
    print("LITERARY TRANSFORMER — CONTINUATION SFT")
    print("=" * 60)

    print("Device:", device)
    print("BF16:", use_bf16)
    print("Steps:", config.max_steps)
    print("Learning rate:", config.learning_rate)
    print("Batch size:", config.batch_size)
    print("Gradient accumulation:", config.gradient_accumulation_steps)

    # --------------------------------------
    # DATASETS
    # --------------------------------------

    train_dataset = SFTDataset(
        config.dataset_dir,
        split="train",
        seq_len=config.seq_len,
    )

    val_dataset = SFTDataset(
        config.dataset_dir,
        split="validation",
        seq_len=config.seq_len,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
    )

    print("Training examples:", len(train_dataset))
    print("Validation examples:", len(val_dataset))

    # --------------------------------------
    # MODEL
    # --------------------------------------

    model = LiteraryTransformer(model_config).to(device)

    if not os.path.exists(config.base_checkpoint):
        raise FileNotFoundError(config.base_checkpoint)

    checkpoint = torch.load(
        config.base_checkpoint,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model"])

    print("Base checkpoint loaded.")
    print("Base training step:", checkpoint["step"])

    optimizer = get_optimizer(model)

    # --------------------------------------
    # INITIAL VALIDATION
    # --------------------------------------

    os.makedirs(config.checkpoint_dir, exist_ok=True)

    best_path = os.path.join(
        config.checkpoint_dir,
        "best.pt",
    )

    latest_path = os.path.join(
        config.checkpoint_dir,
        "latest.pt",
    )

    best_val_loss = float("inf")

    initial_val_loss = evaluate(
        model,
        val_loader,
        device,
        use_bf16,
    )

    print(f"Initial validation loss: {initial_val_loss:.4f}")

    best_val_loss = initial_val_loss

    save_checkpoint(
        best_path,
        model,
        optimizer,
        0,
        best_val_loss,
    )

    # --------------------------------------
    # TRAINING
    # --------------------------------------

    optimizer.zero_grad(set_to_none=True)

    start_time = time.time()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    train_iterator = iter(train_loader)

    model.train()

    for step in range(config.max_steps):

        current_step = step + 1
        lr = get_sft_lr(step)

        for group in optimizer.param_groups:
            group["lr"] = lr

        accumulated_loss = 0.0

        for micro_step in range(
            config.gradient_accumulation_steps
        ):
            try:
                x, y, mask = next(train_iterator)

            except StopIteration:
                train_iterator = iter(train_loader)
                x, y, mask = next(train_iterator)

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                loss = calculate_masked_loss(
                    model,
                    x,
                    y,
                    mask,
                )

                loss = loss / config.gradient_accumulation_steps

            loss.backward()

            accumulated_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config.max_grad_norm,
        )

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        # ----------------------------------
        # LOGGING
        # ----------------------------------

        if current_step == 1 or current_step % 10 == 0:
            elapsed = time.time() - start_time

            print(
                f"Step {current_step:5d}/{config.max_steps} | "
                f"Loss: {accumulated_loss:.4f} | "
                f"LR: {lr:.7f} | "
                f"Grad norm: {grad_norm.item():.3f} | "
                f"Time: {elapsed:.1f}s"
            )

        # ----------------------------------
        # VALIDATION
        # ----------------------------------

        if (
            current_step % config.eval_interval == 0
            or current_step == config.max_steps
        ):
            val_loss = evaluate(
                model,
                val_loader,
                device,
                use_bf16,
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

                print("New best SFT checkpoint saved.")

        # ----------------------------------
        # SAVE LATEST
        # ----------------------------------

        if (
            current_step % config.save_interval == 0
            or current_step == config.max_steps
        ):
            save_checkpoint(
                latest_path,
                model,
                optimizer,
                current_step,
                best_val_loss,
            )

            print("Latest SFT checkpoint saved.")

    # --------------------------------------
    # FINISH
    # --------------------------------------

    elapsed = time.time() - start_time

    print("\n" + "=" * 60)
    print("SFT TRAINING FINISHED")
    print("=" * 60)

    print("Steps:", config.max_steps)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Training time: {elapsed / 60:.1f} minutes")

    if device.type == "cuda":
        peak_memory = (
            torch.cuda.max_memory_allocated() / 1024**3
        )

        print(f"Peak GPU memory: {peak_memory:.2f} GB")


if __name__ == "__main__":
    main()
