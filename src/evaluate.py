"""Evaluate a trained DeepFakeVoiceDetector checkpoint on an ASVspoof split."""

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import ASVspoofDataset
from src.model import DeepFakeVoiceDetector
from src.train import evaluate_model, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DeepFakeVoiceDetector checkpoint.")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to YAML config."
    )
    parser.add_argument("--audio-dir", type=str, default=None)
    parser.add_argument("--protocol", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config) if os.path.isfile(args.config) else {}
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})

    audio_dir = args.audio_dir or data_cfg.get("eval_audio_dir", "./LA/ASVspoof2019_LA_eval/flac")
    protocol = args.protocol or data_cfg.get(
        "eval_protocol", "./LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"
    )
    checkpoint = args.checkpoint or train_cfg.get("checkpoint_path", "best_model_deepfake.pth")
    batch_size = args.batch_size or train_cfg.get("batch_size", 32)
    num_workers = (
        args.num_workers if args.num_workers is not None else train_cfg.get("num_workers", 0)
    )

    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    print(f"Evaluating on device: {device}")

    eval_ds = ASVspoofDataset(audio_dir, protocol, transform=None, is_train=False)
    eval_loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    print(f"Evaluation samples: {len(eval_ds)}")

    model = DeepFakeVoiceDetector().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    criterion = nn.BCEWithLogitsLoss()

    loss, metrics = evaluate_model(model, eval_loader, criterion, device)
    acc = metrics["accuracy"] * 100.0
    eer = metrics["eer"] * 100.0
    auc = metrics["roc_auc"]
    cm = metrics["confusion_matrix"]

    print(
        f"Eval Loss: {loss:.4f} | Accuracy: {acc:.2f}% | "
        f"EER: {eer:.2f}% | ROC-AUC: {auc:.4f}"
    )
    print(f"Confusion Matrix [Bonafide=0, Deepfake=1]: {cm}")


if __name__ == "__main__":
    main()
