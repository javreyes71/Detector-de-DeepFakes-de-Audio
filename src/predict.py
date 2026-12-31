"""CLI inference script for classifying audio files as bonafide or deepfake."""

import argparse
import os
from typing import Dict, List

import torch

from src.features import audio_to_tensor
from src.model import DeepFakeVoiceDetector

SUPPORTED_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3", ".m4a")


def predict_file(
    model: DeepFakeVoiceDetector,
    file_path: str,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Run inference on a single audio file and return label and spoof probability."""
    tensor = audio_to_tensor(file_path=file_path, random_crop=False)
    tensor = tensor.unsqueeze(0).to(device)  # (1, 1, 128, 128)

    with torch.no_grad():
        logit = model(tensor).squeeze()
        spoof_prob = float(torch.sigmoid(logit).item())

    label = "DEEPFAKE" if spoof_prob > threshold else "BONAFIDE"
    return {
        "file": file_path,
        "label": label,
        "spoof_probability": spoof_prob,
    }


def collect_audio_files(input_path: str) -> List[str]:
    """Collect audio file paths from a file or directory."""
    if os.path.isfile(input_path):
        return [input_path]
    if os.path.isdir(input_path):
        files = [
            os.path.join(input_path, f)
            for f in sorted(os.listdir(input_path))
            if f.lower().endswith(SUPPORTED_EXTENSIONS)
        ]
        if not files:
            raise FileNotFoundError(f"No supported audio files found in {input_path}")
        return files
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict whether audio is bonafide or a deepfake.")
    parser.add_argument(
        "input", type=str, help="Path to an audio file or directory of audio files."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="best_model_deepfake.pth",
        help="Path to trained model weights (.pth).",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}. "
            "Train the model first with `python -m src.train`."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepFakeVoiceDetector().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()

    files = collect_audio_files(args.input)
    for file_path in files:
        result = predict_file(model, file_path, device, threshold=args.threshold)
        prob_pct = result["spoof_probability"] * 100.0
        print(f"{result['file']} -> {result['label']} (deepfake prob: {prob_pct:.2f}%)")


if __name__ == "__main__":
    main()
