
from torch.utils.data import DataLoader

from training.dataset import TextDataset


def main():
    dataset = TextDataset(
        "data/processed/tokenized/train.bin",
        seq_len=512
    )

    print("Количество обучающих примеров:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True
    )

    inputs, targets = next(iter(loader))

    print("Input shape:", inputs.shape)
    print("Target shape:", targets.shape)

    print("\nПервые 10 входных токенов:")
    print(inputs[0, :10].tolist())

    print("\nПервые 10 целевых токенов:")
    print(targets[0, :10].tolist())

    assert inputs.shape == (4, 512)
    assert targets.shape == (4, 512)
    torch_equal = (inputs[:, 1:] == targets[:, :-1]).all().item()
    assert torch_equal

    print("\nСдвиг токенов:", torch_equal)
    print("DATASET TEST: SUCCESS")


if __name__ == "__main__":
    main()
