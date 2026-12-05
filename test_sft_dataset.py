
import torch

from training.sft_dataset import SFTDataset


def test_split(name):
    dataset = SFTDataset(
        "data/processed/sft",
        split=name,
        seq_len=512,
    )

    print(f"\n{name.upper()}")
    print("Examples:", len(dataset))

    x, y, mask = dataset[0]

    print("Input shape:", x.shape)
    print("Target shape:", y.shape)
    print("Mask shape:", mask.shape)

    print("Input dtype:", x.dtype)
    print("Target dtype:", y.dtype)
    print("Mask dtype:", mask.dtype)

    print("Active mask tokens:", int(mask.sum().item()))
    print("Masked tokens:", int((mask == 0).sum().item()))

    assert x.shape == (512,)
    assert y.shape == (512,)
    assert mask.shape == (512,)

    assert x.dtype == torch.long
    assert y.dtype == torch.long

    assert mask.sum() > 0
    assert mask.sum() < 512

    assert torch.all((mask == 0) | (mask == 1))

    # First input token must be [CONTINUE].
    assert x[0].item() == 5

    # Every active target position must correspond
    # to a real, non-padding target.
    assert torch.all(y[mask.bool()] != 0)

    print("TEST: SUCCESS")


if __name__ == "__main__":
    test_split("train")
    test_split("validation")

    print("\nALL SFT DATASET TESTS PASSED")
