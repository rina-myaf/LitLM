
import numpy as np
import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    def __init__(self, file_path, seq_len=512):
        self.seq_len = seq_len

        self.data = np.memmap(
            file_path,
            dtype=np.uint16,
            mode="r"
        )

        self.num_samples = len(self.data) - seq_len

        if self.num_samples <= 0:
            raise ValueError(
                f"Недостаточно токенов в файле: {file_path}"
            )

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        chunk = self.data[index:index + self.seq_len + 1].astype(
            np.int64
        )

        input_ids = torch.from_numpy(chunk[:-1].copy())
        targets = torch.from_numpy(chunk[1:].copy())

        return input_ids, targets
