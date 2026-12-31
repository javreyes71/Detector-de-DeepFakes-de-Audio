"""Audio loading and Log-Mel spectrogram feature extraction."""

from typing import Callable, Optional, Tuple

import librosa
import numpy as np
import torch


def load_audio(
    file_path: str,
    sample_rate: int = 16000,
) -> Tuple[np.ndarray, int]:
    """Load an audio file as mono at the target sample rate and peak-normalize it."""
    y, sr = librosa.load(file_path, sr=sample_rate, mono=True)
    peak = np.max(np.abs(y)) if len(y) > 0 else 0.0
    if peak > 0:
        y = y / peak
    return y, sr


def extract_log_mel(
    y: np.ndarray,
    sr: int = 16000,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
    fmax: Optional[int] = 8000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Mel and Log-Mel spectrograms from a 1D waveform."""
    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmax=fmax,
    )
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec, log_mel


def normalize_and_pad(
    log_mel: np.ndarray,
    max_time_steps: int = 128,
    random_crop: bool = False,
) -> np.ndarray:
    """Standardize a Log-Mel spectrogram and pad or crop its time dimension."""
    mean = np.mean(log_mel)
    std = np.std(log_mel) + 1e-6
    normalized = (log_mel - mean) / std

    time_steps = normalized.shape[1]
    if time_steps < max_time_steps:
        pad_width = max_time_steps - time_steps
        normalized = np.pad(normalized, ((0, 0), (0, pad_width)), mode="constant")
    elif time_steps > max_time_steps:
        if random_crop:
            start = np.random.randint(0, time_steps - max_time_steps)
            normalized = normalized[:, start : start + max_time_steps]
        else:
            normalized = normalized[:, :max_time_steps]

    return normalized


def audio_to_tensor(
    file_path: str,
    sample_rate: int = 16000,
    max_time_steps: int = 128,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
    fmax: Optional[int] = 8000,
    transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    random_crop: bool = False,
) -> torch.Tensor:
    """Convert an audio file into a (1, n_mels, max_time_steps) float32 tensor."""
    y, sr = load_audio(file_path, sample_rate=sample_rate)

    if transform is not None:
        y = transform(y)
        peak = np.max(np.abs(y)) if len(y) > 0 else 0.0
        if peak > 0:
            y = y / peak

    _, log_mel = extract_log_mel(
        y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmax=fmax,
    )
    processed = normalize_and_pad(
        log_mel,
        max_time_steps=max_time_steps,
        random_crop=random_crop,
    )
    return torch.tensor(processed, dtype=torch.float32).unsqueeze(0)
