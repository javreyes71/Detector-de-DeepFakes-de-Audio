"""Training and validation pipeline for DeepFakeVoiceDetector."""

import argparse
import os
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader, Subset

from src.dataset import ASVspoofDataset
from src.metrics import compute_classification_metrics
from src.model import DeepFakeVoiceDetector


def audio_augmentations(y: np.ndarray) -> np.ndarray:
    """Apply random Gaussian noise or gain scaling for training robustness."""
    if np.random.rand() < 0.5:
        return y

    aug_type = np.random.choice(["noise", "gain"])
    if aug_type == "noise":
        peak = np.max(np.abs(y)) if len(y) > 0 else 0.0
        noise_amp = 0.005 * np.random.rand() * peak
        y = y + noise_amp * np.random.normal(size=len(y))
    elif aug_type == "gain":
        gain_factor = 0.8 + (np.random.rand() * 0.4)
        y = y * gain_factor

    return y


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, Any]]:
    """Evaluate model loss and classification metrics on a DataLoader."""
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs).squeeze(1)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            probs = torch.sigmoid(outputs)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    avg_loss = running_loss / max(len(loader), 1)
    metrics = compute_classification_metrics(
        np.array(all_labels),
        np.array(all_probs),
    )
    return avg_loss, metrics


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DeepFakeVoiceDetector on ASVspoof 2019 LA.")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to YAML config."
    )
    parser.add_argument("--train-audio-dir", type=str, default=None)
    parser.add_argument("--train-protocol", type=str, default=None)
    parser.add_argument("--val-audio-dir", type=str, default=None)
    parser.add_argument("--val-protocol", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--output", type=str, default=None, help="Checkpoint output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config) if os.path.isfile(args.config) else {}

    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("training", {})

    train_audio_dir = args.train_audio_dir or data_cfg.get(
        "train_audio_dir", "./LA/ASVspoof2019_LA_train/flac"
    )
    train_protocol = args.train_protocol or data_cfg.get(
        "train_protocol", "./LA/ASVspoof2019_LA_train/ASVspoof2019.LA.cm.train.trn.txt"
    )
    val_audio_dir = args.val_audio_dir or data_cfg.get("val_audio_dir")
    val_protocol = args.val_protocol or data_cfg.get("val_protocol")

    batch_size = args.batch_size or train_cfg.get("batch_size", 32)
    learning_rate = args.lr or train_cfg.get("learning_rate", 1e-4)
    num_epochs = args.epochs or train_cfg.get("num_epochs", 15)
    weight_decay = train_cfg.get("weight_decay", 1e-4)
    num_workers = (
        args.num_workers if args.num_workers is not None else train_cfg.get("num_workers", 0)
    )
    seed = train_cfg.get("seed", 42)
    checkpoint_path = args.output or train_cfg.get("checkpoint_path", "best_model_deepfake.pth")

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (
        device.type == "cpu"
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        device = torch.device("mps")
    print(f"Device: {device}")

    if val_audio_dir and val_protocol:
        train_ds = ASVspoofDataset(
            train_audio_dir, train_protocol, transform=audio_augmentations, is_train=True
        )
        val_ds = ASVspoofDataset(val_audio_dir, val_protocol, transform=None, is_train=False)
    else:
        # Fallback deterministic 80/20 split when dedicated dev protocol is not provided
        train_full = ASVspoofDataset(
            train_audio_dir, train_protocol, transform=audio_augmentations, is_train=True
        )
        val_full = ASVspoofDataset(
            train_audio_dir, train_protocol, transform=None, is_train=False
        )
        indices = np.random.permutation(len(train_full)).tolist()
        split = int(np.floor(0.8 * len(train_full)))
        train_ds = Subset(train_full, indices[:split])
        val_ds = Subset(val_full, indices[split:])

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    print(f"Samples: {len(train_ds)} Train | {len(val_ds)} Val")

    model = DeepFakeVoiceDetector().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    best_eer = float("inf")
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for i, (inputs, labels) in enumerate(train_loader):
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs).squeeze(1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if i % 100 == 0:
                print(f"Epoch {epoch + 1} [Batch {i}] Loss: {loss.item():.4f}")

        val_loss, metrics = evaluate_model(model, val_loader, criterion, device)
        val_acc = metrics["accuracy"] * 100.0
        val_eer = metrics["eer"] * 100.0 if not np.isnan(metrics["eer"]) else float("nan")
        val_auc = metrics["roc_auc"]

        print(
            f"Epoch {epoch + 1}/{num_epochs} -> "
            f"Train Loss: {running_loss / max(len(train_loader), 1):.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
            f"Val EER: {val_eer:.2f}% | Val AUC: {val_auc:.4f}"
        )

        # Save best checkpoint prioritizing lowest EER (or highest accuracy if EER is NaN)
        improved = (not np.isnan(val_eer) and val_eer < best_eer) or (
            np.isnan(val_eer) and val_acc > best_val_acc
        )
        if improved:
            best_eer = val_eer
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            print(
                f"Checkpoint saved to {checkpoint_path} "
                f"(Acc: {val_acc:.2f}%, EER: {val_eer:.2f}%)"
            )

    print(f"Training finished. Best Val Acc: {best_val_acc:.2f}% | Best EER: {best_eer:.2f}%")


if __name__ == "__main__":
    main()
