"""PyTorch Dataset for ASVspoof 2019 Logical Access (LA) protocols."""

import logging
import os
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.features import audio_to_tensor

logger = logging.getLogger(__name__)


class ASVspoofDataset(Dataset):
    """Dataset loader for ASVspoof 2019 LA audio files and protocol labels."""

    def __init__(
        self,
        base_dir: str,
        protocol_file_path: str,
        transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        is_train: bool = True,
        sample_rate: int = 16000,
        max_time_steps: int = 128,
        audio_ext: str = ".flac",
        strict: bool = False,
    ) -> None:
        if not os.path.isdir(base_dir):
            raise FileNotFoundError(f"Audio directory not found: {base_dir}")
        if not os.path.isfile(protocol_file_path):
            raise FileNotFoundError(f"Protocol file not found: {protocol_file_path}")

        self.base_dir = base_dir
        self.protocol_file_path = protocol_file_path
        self.transform = transform
        self.is_train = is_train
        self.sample_rate = sample_rate
        self.max_time_steps = max_time_steps
        self.audio_ext = audio_ext
        self.strict = strict

        self.protocol_df = pd.read_csv(
            protocol_file_path,
            sep=" ",
            header=None,
            names=["speaker", "filename", "system_id", "null", "label"],
        )
        self.protocol_df["target"] = self.protocol_df["label"].apply(
            lambda x: 0 if x == "bonafide" else 1
        )

    def __len__(self) -> int:
        return len(self.protocol_df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.protocol_df.iloc[idx]
        filename = row["filename"]
        target = row["target"]
        file_path = os.path.join(self.base_dir, f"{filename}{self.audio_ext}")

        try:
            feature_tensor = audio_to_tensor(
                file_path=file_path,
                sample_rate=self.sample_rate,
                max_time_steps=self.max_time_steps,
                transform=self.transform if self.is_train else None,
                random_crop=self.is_train,
            )
            return feature_tensor, torch.tensor(target, dtype=torch.float32)
        except Exception as exc:
            if self.strict:
                raise RuntimeError(f"Failed to load audio {file_path}: {exc}") from exc
            logger.warning("Failed to load %s (%s); returning zero tensor.", file_path, exc)
            return (
                torch.zeros((1, 128, self.max_time_steps), dtype=torch.float32),
                torch.tensor(target, dtype=torch.float32),
            )
