"""Generate Mel and Log-Mel spectrogram PNGs for sample audio files."""

import argparse
import os
from typing import List

import librosa.display
import matplotlib.pyplot as plt

from src.features import extract_log_mel, load_audio


def save_spectrograms(audio_paths: List[str], output_dir: str = "espectrogramas") -> None:
    """Generate and save Mel and Log-Mel spectrogram plots for each audio file."""
    os.makedirs(output_dir, exist_ok=True)

    for audio_path in audio_paths:
        print(f"Procesando {audio_path}...")
        y, sr = load_audio(audio_path, sample_rate=16000)
        mel_spec, log_mel = extract_log_mel(y, sr=sr, n_mels=128, fmax=8000)
        stem = os.path.splitext(os.path.basename(audio_path))[0]

        plt.figure(figsize=(10, 4))
        librosa.display.specshow(mel_spec, sr=sr, x_axis="time", y_axis="mel", fmax=8000)
        plt.title(f"Espectrograma Mel - {os.path.basename(audio_path)}")
        plt.colorbar(format="%+2.0f")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{stem}_mel.png"), dpi=150)
        plt.close()

        plt.figure(figsize=(10, 4))
        librosa.display.specshow(log_mel, sr=sr, x_axis="time", y_axis="mel", fmax=8000)
        plt.title(f"Espectrograma Log-Mel - {os.path.basename(audio_path)}")
        plt.colorbar(format="%+2.0f dB")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{stem}_logmel.png"), dpi=150)
        plt.close()

    print(f"Espectrogramas generados en la carpeta '{output_dir}'")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Mel and Log-Mel spectrograms.")
    parser.add_argument(
        "files",
        nargs="*",
        default=["samples/prueba1.ogg", "samples/prueba2.ogg"],
        help="Audio files to plot.",
    )
    parser.add_argument("--output-dir", type=str, default="espectrogramas")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    save_spectrograms(args.files, output_dir=args.output_dir)
