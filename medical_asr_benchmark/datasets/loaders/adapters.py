"""
Dataset adapters — each class knows how to load one dataset into the standard format.

STANDARD SAMPLE FORMAT
----------------------
Every sample returned by any adapter is a dict:
    {
        'audio_path': str,       # absolute path to audio file on disk
        'transcript': str,       # UPPERCASED reference text (for jiwer)
        'duration': float,       # audio length in seconds
        'dataset_name': str,     # which dataset it came from
    }

WHY UPPERCASE TRANSCRIPTS
-------------------------
Most ASR models output mixed case. Uppercasing both reference and hypothesis
before WER computation removes case sensitivity as a source of error.
This is the standard in ASR benchmarking (Kaldi, ESPnet, HuggingFace leaderboard).

WHY SAVE HF AUDIO TO DISK
--------------------------
HuggingFace datasets load audio lazily as numpy arrays in memory.
Some models (Parakeet) require a file path, not a numpy array.
We save all HF audio to /tmp/ so every model receives a consistent
audio_path — this also makes benchmarking reproducible.
"""

import os
import logging
import tempfile
import numpy as np
import pandas as pd
import soundfile as sf
import torchaudio
from pathlib import Path
from typing import List, Dict, Any
from datasets import load_dataset
from tqdm import tqdm

log = logging.getLogger(__name__)

# Cache dir for HF audio files saved to disk
HF_AUDIO_CACHE = Path('/tmp/medasr_audio_cache')
HF_AUDIO_CACHE.mkdir(parents=True, exist_ok=True)


def _normalise_text(text: str) -> str:
    """Uppercase + strip whitespace. Applied to all reference transcripts."""
    return ' '.join(str(text).upper().split())


def _save_hf_audio(audio_dict: dict, cache_name: str) -> str:
    """
    Save a HuggingFace audio dict (containing 'array' and 'sampling_rate') to a WAV file.
    Returns the file path. Skips writing if already cached.

    WHY: HF loads audio as in-memory numpy arrays with no file path.
         saving to disk makes all models work with a unified interface.
    """
    path = HF_AUDIO_CACHE / f'{cache_name}.wav'
    if path.exists():
        return str(path)
    array = np.array(audio_dict['array'], dtype=np.float32)
    sr = audio_dict['sampling_rate']
    sf.write(str(path), array, sr)
    return str(path)


def _validate_sample(item: dict, dataset_name: str) -> dict | None:
    """
    Validate a single sample. Returns None if the sample should be skipped.
    Checks:
    - File exists on disk
    - File is decodable by torchaudio
    - Transcript is a non-empty string
    """
    path = item.get('audio_path', '')
    text = item.get('transcript', '')

    if not path or not os.path.exists(path):
        return None
    if not text or not isinstance(text, str) or len(text.strip()) == 0:
        return None
    try:
        info = torchaudio.info(path)
        duration = info.num_frames / info.sample_rate
    except Exception:
        return None
    # Skip very short (<0.5s) or very long (>60s) clips — likely corrupt or silence
    if duration < 0.5 or duration > 60.0:
        return None

    return {
        'audio_path': path,
        'transcript': _normalise_text(text),
        'duration': duration,
        'dataset_name': dataset_name,
    }


class BaseAdapter:
    def __init__(self, name: str):
        self.name = name

    def load(self, max_samples: int = None) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def _validate_all(self, raw: List[Dict]) -> List[Dict]:
        clean, skipped = [], 0
        for item in tqdm(raw, desc=f'Validating {self.name}', leave=False):
            validated = _validate_sample(item, self.name)
            if validated:
                clean.append(validated)
            else:
                skipped += 1
        log.info(f'{self.name}: {len(clean)} valid samples, {skipped} skipped')
        return clean


class EkacareAdapter(BaseAdapter):
    """
    ekacare/eka-medical-asr-evaluation-dataset
    Indian medical ASR dataset. Includes doctor dictation and patient speech.
    HuggingFace dataset with 'audio' column (HF audio dict) and 'text' transcript.
    """
    def load(self, max_samples: int = None) -> List[Dict]:
        log.info('Loading Ekacare dataset...')
        try:
            ds = load_dataset(
                'ekacare/eka-medical-asr-evaluation-dataset',
                split='test'
            )
        except Exception as e:
            log.error(f'Failed to load Ekacare: {e}')
            return []

        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))

        raw = []
        for i, row in enumerate(tqdm(ds, desc='Ekacare audio', leave=False)):
            try:
                # FIX vs original: save HF audio to disk so path exists
                audio_path = _save_hf_audio(row['audio'], f'ekacare_{i:05d}')
                raw.append({'audio_path': audio_path, 'transcript': row.get('text', '')})
            except Exception as e:
                log.debug(f'Ekacare sample {i} error: {e}')

        return self._validate_all(raw)


class MedDialogAdapter(BaseAdapter):
    """
    aline-gassenn/MedDialog-Audio
    Medical dialog conversations with audio.
    Uses 'audio' and 'transcription' columns.

    NOTE: This dataset may have limited availability. We handle failures gracefully.
    """
    def load(self, max_samples: int = None) -> List[Dict]:
        log.info('Loading MedDialog-Audio dataset...')
        try:
            ds = load_dataset('aline-gassenn/MedDialog-Audio',
            split=f'train[:{max_samples}]' if max_samples else 'train')
        except Exception as e:
            log.warning(f'MedDialog-Audio unavailable: {e}. Returning empty list.')
            return []

        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))

        raw = []
        for i, row in enumerate(tqdm(ds, desc='MedDialog audio', leave=False)):
            try:
                audio_path = _save_hf_audio(row['audio'], f'meddialog_{i:05d}')
                text = row.get('transcription', row.get('text', ''))
                raw.append({'audio_path': audio_path, 'transcript': text})
            except Exception as e:
                log.debug(f'MedDialog sample {i} error: {e}')

        return self._validate_all(raw)


class LibriSpeechAdapter(BaseAdapter):
    """
    LibriSpeech test-clean — standard general ASR benchmark.
    Used as a baseline to ensure medical fine-tuning does not degrade
    general speech recognition (catastrophic forgetting check).

    Expected WER on test-clean:
      whisper-small:    ~4%
      whisper-large-v3: ~2%
      faster-whisper large-v3: ~2%

    IMPORTANT NOTE on split name:
    The original code used split='test.clean' — this is WRONG.
    The HuggingFace split is 'test.clean' for the librispeech_asr dataset.
    Using 'test' would load test-other (noisier). Fixed here.
    """
    def load(self, max_samples: int = None) -> List[Dict]:
        log.info('Loading LibriSpeech test-clean...')
        try:
            ds = load_dataset(
                'librispeech_asr',
                'clean',
                split='test'      # FIX: was 'test.clean' which doesn't exist
              
            )
        except Exception as e:
            log.error(f'Failed to load LibriSpeech: {e}')
            return []

        if max_samples:
            ds = ds.select(range(min(max_samples, len(ds))))

        raw = []
        for i, row in enumerate(tqdm(ds, desc='LibriSpeech audio', leave=False)):
            try:
                audio_path = _save_hf_audio(row['audio'], f'libri_{i:05d}')
                raw.append({'audio_path': audio_path, 'transcript': row['text']})
            except Exception as e:
                log.debug(f'LibriSpeech sample {i} error: {e}')

        return self._validate_all(raw)


class MedIntentKaggleAdapter(BaseAdapter):
    """
    Medical Speech Transcription and Intent — Kaggle dataset.
    Requires the dataset to be added to the Kaggle notebook under:
    /kaggle/input/medical-speech-transcription-and-intent/

    CSV columns: file_name (audio filename), phrase (transcript)
    Audio files are in the 'recordings/' subdirectory.
    """
    KAGGLE_DIR = '/kaggle/input/medical-speech-transcription-and-intent'

    def load(self, max_samples: int = None) -> List[Dict]:
        csv_path = os.path.join(self.KAGGLE_DIR, 'overview-of-recordings.csv')
        audio_dir = os.path.join(self.KAGGLE_DIR, 'recordings')

        if not os.path.exists(csv_path):
            log.warning(
                f'MedIntent Kaggle dataset not found at {csv_path}. '
                'Add it via: Notebook Settings → Add Data → '
                'medical-speech-transcription-and-intent'
            )
            return []

        df = pd.read_csv(csv_path)
        if max_samples:
            df = df.head(max_samples)

        raw = []
        for _, row in df.iterrows():
            raw.append({
                'audio_path': os.path.join(audio_dir, str(row['file_name'])),
                'transcript': str(row.get('phrase', row.get('text', ''))),
            })

        return self._validate_all(raw)


def load_all_datasets(max_samples_per_dataset: int = None) -> List[Dict]:
    """
    Convenience function: load all datasets and concatenate.
    Pass max_samples_per_dataset for dry runs.
    """
    adapters = [
        EkacareAdapter('Ekacare'),
        MedDialogAdapter('MedDialog'),
        LibriSpeechAdapter('LibriSpeech'),
        MedIntentKaggleAdapter('MedIntent'),
    ]
    all_samples = []
    for adapter in adapters:
        samples = adapter.load(max_samples=max_samples_per_dataset)
        all_samples.extend(samples)
        log.info(f'{adapter.name}: {len(samples)} samples loaded')

    log.info(f'Total samples across all datasets: {len(all_samples)}')
    return all_samples
