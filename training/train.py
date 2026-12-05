
import argparse
import os
import time

import torch
from torch.utils.data import DataLoader, RandomSampler

from config.model_config import ModelConfig
from config.train_config import TrainConfig
from model.language_model import LiteraryTransformer
from training.dataset import TextDataset
from training.scheduler import get_lr


def get_optimizer(model, config):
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
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=(0.9, 0.95),
    )

    return optimizer


@torch.no_grad()
def evaluate(model, loader, device, batches):
    model.eval()
    losses = []

    for i, (x, y) in enumerate(loader):
        if i >= batches:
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


def save_checkpoint(path, model, optimizer, step, best_val_loss):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = TrainConfig()
    model_config = ModelConfig()

    max_steps = args.max_steps or config.max_steps

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    print("=" * 55)
    print("LITERARY TRANSFORMER — TRAINING")
    print("=" * 55)
    print("Device:", device)
    print("BF16:", use_bf16)
    print("Max steps:", max_steps)
    print("Batch size:", config.batch_size)
    print("Gradient accumulation:", config.gradient_accumulation_steps)

    # Datasets
    train_dataset = TextDataset(
        config.train_path,
        seq_len=config.seq_len,
    )

    val_dataset = TextDataset(
        config.validation_path,
        seq_len=config.seq_len,
    )

    # Random sampling with replacement avoids creating
    # a huge random permutation of all dataset indices.
    sampler = RandomSampler(
        train_dataset,
        replacement=True,
        num_samples=(
            max_steps
            * config.gradient_accumulation_steps
            * config.batch_size
        ),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
    )

    # Model
    model = LiteraryTransformer(model_config).to(device)

    print("Parameters:", sum(p.numel() for p in model.parameters()))

    optimizer = get_optimizer(model, config)

    start_step = 0
    best_val_loss = float("inf")

    os.makedirs(config.checkpoint_dir, exist_ok=True)

    latest_path = os.path.join(config.checkpoint_dir, "latest.pt")
    best_path = os.path.join(config.checkpoint_dir, "best.pt")

    # Resume
    if args.resume:
        if not os.path.exists(latest_path):
            raise FileNotFoundError("Checkpoint not found: " + latest_path)

        checkpoint = torch.load(
            latest_path,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

        start_step = checkpoint["step"]
        best_val_loss = checkpoint["best_val_loss"]

        print("Resumed from step:", start_step)

    # Initial validation
    val_loss = evaluate(
        model,
        val_loader,
        device,
        config.eval_batches,
    )

    print(f"Initial validation loss: {val_loss:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        save_checkpoint(
            best_path,
            model,
            optimizer,
            start_step,
            best_val_loss,
        )

    train_iterator = iter(train_loader)

    optimizer.zero_grad(set_to_none=True)

    start_time = time.time()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for step in range(start_step, max_steps):

        current_step = step + 1
        lr = get_lr(step, config)

        for group in optimizer.param_groups:
            group["lr"] = lr

        accumulated_loss = 0.0

        for micro_step in range(config.gradient_accumulation_steps):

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
                loss = loss / config.gradient_accumulation_steps

            loss.backward()
            accumulated_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config.max_grad_norm,
        )

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        train_loss = accumulated_loss

        # Logging
        if current_step == 1 or current_step % 10 == 0:
            elapsed = time.time() - start_time

            print(
                f"Step {current_step:5d}/{max_steps} | "
                f"Train loss: {train_loss:.4f} | "
                f"LR: {lr:.7f} | "
                f"Grad norm: {grad_norm.item():.3f} | "
                f"Time: {elapsed:.1f}s"
            )

        # Validation
        should_validate = (
            current_step % config.eval_interval == 0
            or current_step == max_steps
        )

        if should_validate:
            val_loss = evaluate(
                model,
                val_loader,
                device,
                config.eval_batches,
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

        # Save latest checkpoint
        if (
            current_step % config.save_interval == 0
            or current_step == max_steps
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

    print("\n" + "=" * 55)
    print("TRAINING FINISHED")
    print("=" * 55)
    print(f"Steps: {max_steps}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Training time: {elapsed / 60:.1f} minutes")

    if device.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated() / 1024**3
        print(f"Peak GPU memory: {peak_memory:.2f} GB")


if __name__ == "__main__":
    main()
