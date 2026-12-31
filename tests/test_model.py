"""Unit tests for DeepFakeVoiceDetector."""

import torch

from src.model import DeepFakeVoiceDetector


def test_model_output_shape_batch() -> None:
    model = DeepFakeVoiceDetector()
    x = torch.randn(4, 1, 128, 128)
    out = model(x)
    assert out.shape == (4, 1)
    assert not torch.isnan(out).any()


def test_model_output_shape_single_sample() -> None:
    model = DeepFakeVoiceDetector()
    model.eval()
    x = torch.randn(1, 1, 128, 128)
    out = model(x)
    assert out.shape == (1, 1)
