"""Unit tests for ASVspoofDataset."""

import pytest
import torch

from src.dataset import ASVspoofDataset


def test_missing_directory_raises(tmp_path) -> None:
    protocol = tmp_path / "proto.txt"
    protocol.write_text("LA_0001 LA_T_1000137 - - bonafide\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        ASVspoofDataset(str(tmp_path / "missing"), str(protocol))


def test_protocol_parsing_and_missing_audio_fallback(tmp_path) -> None:
    audio_dir = tmp_path / "flac"
    audio_dir.mkdir()
    protocol = tmp_path / "proto.txt"
    protocol.write_text(
        "LA_0001 LA_T_001 - - bonafide\nLA_0002 LA_T_002 - A01 spoof\n",
        encoding="utf-8",
    )

    ds = ASVspoofDataset(str(audio_dir), str(protocol), strict=False)
    assert len(ds) == 2

    x0, y0 = ds[0]
    x1, y1 = ds[1]
    assert x0.shape == (1, 128, 128)
    assert torch.equal(y0, torch.tensor(0.0))
    assert torch.equal(y1, torch.tensor(1.0))

    ds_strict = ASVspoofDataset(str(audio_dir), str(protocol), strict=True)
    with pytest.raises(RuntimeError):
        _ = ds_strict[0]
