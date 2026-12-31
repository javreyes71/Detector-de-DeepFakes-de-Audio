"""Unit tests for audio feature extraction."""

import numpy as np

from src.features import extract_log_mel, normalize_and_pad


def test_extract_log_mel_shape() -> None:
    sr = 16000
    y = np.random.randn(sr * 2).astype(np.float32)
    mel, log_mel = extract_log_mel(y, sr=sr, n_mels=128, n_fft=2048, hop_length=512)
    assert mel.shape[0] == 128
    assert log_mel.shape == mel.shape


def test_normalize_and_pad_shorter() -> None:
    spec = np.random.randn(128, 60)
    out = normalize_and_pad(spec, max_time_steps=128, random_crop=False)
    assert out.shape == (128, 128)
    assert np.allclose(out[:, 60:], 0.0)


def test_normalize_and_pad_longer() -> None:
    spec = np.random.randn(128, 250)
    out_det = normalize_and_pad(spec, max_time_steps=128, random_crop=False)
    out_rand = normalize_and_pad(spec, max_time_steps=128, random_crop=True)
    assert out_det.shape == (128, 128)
    assert out_rand.shape == (128, 128)
