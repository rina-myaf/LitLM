
import numpy as np
import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    def __init__(self, file_path, seq_len=512):
        self.seq_len = seq_len

        # Читаем бинарный файл с токенами
        self.data = np.memmap(
            file_path,
            dtype=np.uint16,
            mode="r"
        )

        # Количество возможных обучающих последовательностей
        self.num_samples = len(self.data) - seq_len

        if self.num_samples <= 0:
            raise ValueError(
                f"Недостаточно токенов в файле: {file_path}"
            )

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        # Берём последовательность с одним дополнительным токеном
        chunk = self.data[index:index + self.seq_len + 1].astype(
            np.int64
        )

        # Вход и цель сдвинуты на один токен
        input_ids = torch.from_numpy(chunk[:-1].copy())
        targets = torch.from_numpy(chunk[1:].copy())

        return input_ids, targets
