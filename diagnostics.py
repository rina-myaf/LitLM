
import torch
import sys

from config.model_config import ModelConfig
from model.language_model import LiteraryTransformer


def main():
    print("=" * 55)
    print("ДИАГНОСТИКА LITERARY TRANSFORMER")
    print("=" * 55)

    config = ModelConfig()

    # 1. Device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nPython: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"VRAM: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    # 2. Model
    model = LiteraryTransformer(config).to(device)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\n--- ПАРАМЕТРЫ ---")
    print(f"Всего: {total_params:,}")
    print(f"Обучаемых: {trainable_params:,}")
    print(f"В миллионах: {total_params / 1e6:.2f}M")

    # 3. Input
    batch_size = config.batch_size
    seq_len = config.max_seq_len

    input_ids = torch.randint(
        0,
        config.vocab_size,
        (batch_size, seq_len),
        device=device
    )

    targets = torch.randint(
        0,
        config.vocab_size,
        (batch_size, seq_len),
        device=device
    )

    # 4. Forward
    model.train()

    logits, loss = model(input_ids, targets)

    print("\n--- FORWARD PASS ---")
    print(f"Input shape: {input_ids.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")

    # 5. Backward
    loss.backward()

    print("\n--- BACKWARD PASS ---")

    grad_count = sum(
        1 for p in model.parameters()
        if p.grad is not None
    )

    print(f"Параметров с градиентами: {grad_count}")
    print("Backward: SUCCESS")

    # 6. Memory
    if torch.cuda.is_available():
        torch.cuda.synchronize()

        allocated = torch.cuda.max_memory_allocated() / 1024**3
        reserved = torch.cuda.max_memory_reserved() / 1024**3

        print("\n--- GPU MEMORY ---")
        print(f"Allocated: {allocated:.2f} GB")
        print(f"Reserved: {reserved:.2f} GB")

    print("\n" + "=" * 55)
    print("ДИАГНОСТИКА ЗАВЕРШЕНА")
    print("=" * 55)


if __name__ == "__main__":
    main()
