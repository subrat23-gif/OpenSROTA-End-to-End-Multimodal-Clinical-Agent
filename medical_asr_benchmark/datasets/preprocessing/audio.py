"""
Audio preprocessing utilities.

WHY THIS EXISTS
---------------
All ASR models in this benchmark require:
  - Sample rate: 16,000 Hz  (Whisper was trained on this)
  - Channels: mono         (stereo confuses feature extractors)
  - dtype: float32         ([-1.0, 1.0] range, what PyTorch expects)

Without this standardisation, each model would receive differently-formatted
audio and results would not be comparable.

WHAT TORCHAUDIO DOES
--------------------
torchaudio.load() reads any audio file (WAV, MP3, FLAC, OGG) and returns:
  - waveform: torch.Tensor of shape [channels, samples]
  - sample_rate: int

We then resample, convert to mono, and return a numpy array for model input.
"""

import numpy as np
import torch
import torchaudio
import librosa
import logging
from pathlib import Path

log = logging.getLogger(__name__)

TARGET_SR = 16_000  # Whisper's required sample rate


def preprocess_audio(
    audio_path: str,
    trim_silence: bool = False,
    normalize_loudness: bool = False,
) -> np.ndarray:
    """
    Load and standardise audio to 16kHz mono float32.
    """

    if not Path(audio_path).exists():
        raise FileNotFoundError(f'Audio file not found: {audio_path}')

    try:
        waveform, sr = torchaudio.load(audio_path)
    except Exception as e:
        raise RuntimeError(f'Could not decode {audio_path}: {e}')

    # Stereo -> mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample to 16kHz
    if sr != TARGET_SR:
        resampler = torchaudio.transforms.Resample(
            orig_freq=sr,
            new_freq=TARGET_SR
        )
        waveform = resampler(waveform)

    # Tensor -> numpy
    audio = waveform.squeeze().cpu().numpy().astype(np.float32)

    # Optional silence trimming
    if trim_silence:
        audio, _ = librosa.effects.trim(audio, top_db=30)

    # Prevent empty arrays after trimming
    if len(audio) == 0:
        raise RuntimeError(
            f'Audio became empty after preprocessing: {audio_path}'
        )

    # Optional peak normalization
    if normalize_loudness:
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak

    return audio

def get_audio_duration(audio_path: str) -> float:
    """
    Fast duration calculation from audio metadata.
    """

    try:
        info = torchaudio.info(audio_path)
        return info.num_frames / info.sample_rate
    except Exception:
        waveform, sr = torchaudio.load(audio_path)
        return waveform.shape[1] / sr
