
import os

import numpy as np
import torch
from torch.utils.data import Dataset


class SFTDataset(Dataset):
    def __init__(self, directory, split="train", seq_len=512):
        self.seq_len = seq_len

        inputs_path = os.path.join(
            directory, f"{split}_inputs.bin"
        )
        targets_path = os.path.join(
            directory, f"{split}_targets.bin"
        )
        masks_path = os.path.join(
            directory, f"{split}_masks.bin"
        )

        for path in (inputs_path, targets_path, masks_path):
            if not os.path.exists(path):
                raise FileNotFoundError(path)

        # Determine number of examples from file size.
        bytes_per_example = seq_len * np.dtype(np.uint16).itemsize
        input_size = os.path.getsize(inputs_path)

        if input_size % bytes_per_example != 0:
            raise ValueError("Invalid inputs file size")

        self.num_samples = input_size // bytes_per_example

        self.inputs = np.memmap(
            inputs_path,
            dtype=np.uint16,
            mode="r",
            shape=(self.num_samples, seq_len),
        )

        self.targets = np.memmap(
            targets_path,
            dtype=np.uint16,
            mode="r",
            shape=(self.num_samples, seq_len),
        )

        self.masks = np.memmap(
            masks_path,
            dtype=np.uint8,
            mode="r",
            shape=(self.num_samples, seq_len),
        )

        if (
            os.path.getsize(targets_path)
            != self.num_samples * bytes_per_example
        ):
            raise ValueError("Targets file size mismatch")

        if (
            os.path.getsize(masks_path)
            != self.num_samples * seq_len
        ):
            raise ValueError("Masks file size mismatch")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        x = torch.from_numpy(
            self.inputs[index].astype(np.int64)
        )

        y = torch.from_numpy(
            self.targets[index].astype(np.int64)
        )

        mask = torch.from_numpy(
            self.masks[index].astype(np.float32)
        )

        return x, y, mask
