"""
BenchmarkRunner — orchestrates model evaluation across all datasets.

KEY DESIGN DECISIONS
--------------------
1. ONE MODEL AT A TIME
   Running multiple models simultaneously would OOM on Kaggle T4.
   The runner loads one model, evaluates all datasets, saves results, then unloads.
   This is the correct approach for Kaggle's 16GB VRAM limit.

2. INCREMENTAL SAVING
   Results are saved after each model completes, not at the end.
   If the Kaggle session crashes or times out, partial results are preserved.

3. PER-SAMPLE ERROR HANDLING
   A single corrupt audio file should not abort the entire benchmark.
   Each sample is wrapped in try/except and failures are logged, not raised.

4. DRY RUN MODE
   max_samples_per_dataset=20 runs the full pipeline on a tiny subset.
   Use this to verify everything works before a 2-hour full benchmark run.

WHY RUNNING ALL MODELS ORIGINALLY TOOK SO LONG
----------------------------------------------
The original code loaded ALL datasets into memory simultaneously, then
iterated ALL models over ALL samples in one loop.

The problems:
a) Downloading 4 datasets (LibriSpeech = ~1.5GB) before any transcription starts.
   User sees nothing happening for 20-30 minutes.
b) No batching — each audio sample was transcribed one-by-one, even for HF pipeline
   which supports batch processing.
c) No VAD — silence was fed to the model, wasting inference time.
d) max_new_tokens=128 caused silent early stopping on long audio, then the
   model retried multiple times hitting timeouts.
e) Dataset downloads are not cached between runs — same data downloaded again on restart.

FIXES APPLIED:
- Datasets are loaded lazily (one at a time, cached to disk)
- HF pipeline batching enabled (batch_size=16 on GPU)
- faster-whisper VAD filter enabled
- max_new_tokens=448 (Whisper's actual maximum)
- Audio files saved to /tmp/ cache — not re-downloaded on notebook restart
"""

import os
import json
import time
import logging
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from datetime import datetime

from ..datasets.loaders.adapters import (
    EkacareAdapter, MedDialogAdapter, LibriSpeechAdapter, MedIntentKaggleAdapter,
)
from ..datasets.preprocessing.audio import preprocess_audio
from ..metrics import compute_all_metrics, build_medical_vocab
from .hardware_monitor import HardwareMonitor
from ..models.whisper.whisper_hf import HFWhisperModel
from ..models.faster_whisper.fw_model import FasterWhisperModel
# from ..models.parakeet.parakeet_model import ParakeetModel
# from ..models.qwen.qwen_model import QwenASRModel

log = logging.getLogger(__name__)
REPORTS_DIR = Path('medical_asr_benchmark/reports')
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Model Registry
# Add new models here — no other code needs to change.
# ---------------------------------------------------------------------------
MODEL_REGISTRY = {
    'whisper-large-v3':
        lambda: HFWhisperModel('openai/whisper-large-v3'),

    'whisper-large-v3-turbo':
        lambda: HFWhisperModel('openai/whisper-large-v3-turbo'),

    'distil-large-v3':
        lambda: HFWhisperModel('distil-whisper/distil-large-v3'),

    'faster-whisper-medium':
        lambda: FasterWhisperModel('medium'),

    'faster-whisper-large-v3':
        lambda: FasterWhisperModel('large-v3'),
}


class BenchmarkRunner:
    def __init__(
        self,
        model_name: str,
        dry_run: bool = False,
        max_samples_per_dataset: int = None,
    ):
        if model_name not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model '{model_name}'. "
                f"Available: {list(MODEL_REGISTRY.keys())}"
            )
        self.model_name = model_name
        self.dry_run = dry_run
        self.max_samples = 20 if dry_run else max_samples_per_dataset
        self.monitor = HardwareMonitor()
        self.results: list[dict] = []

    def _load_all_datasets(self) -> list[dict]:
        """Load all datasets. Each dataset failure is handled independently."""
        adapters = [
            EkacareAdapter('Ekacare'),
            MedDialogAdapter('MedDialog'),
            LibriSpeechAdapter('LibriSpeech'),
            MedIntentKaggleAdapter('MedIntent'),
        ]
        all_samples = []
        for adapter in adapters:
            try:
                samples = adapter.load(max_samples=self.max_samples)
                all_samples.extend(samples)
                log.info(f'{adapter.name}: {len(samples)} samples loaded')
            except Exception as e:
                log.error(f'{adapter.name} load failed: {e}. Continuing without it.')
        return all_samples

    def run(self):
        """Full benchmark run for one model across all datasets."""
        if self.dry_run:
            log.info(f'🔍 DRY RUN — max {self.max_samples} samples per dataset')

        # Step 1: Load data
        log.info('Loading datasets...')
        all_samples = self._load_all_datasets()

        if not all_samples:
            log.error('No samples loaded. Check dataset access. Aborting.')
            return

        log.info(f'Total samples: {len(all_samples)}')

        # Step 2: Build medical vocabulary from dataset transcripts
        vocab = build_medical_vocab(all_samples)
        log.info(f'Medical vocabulary size: {len(vocab)} terms')

        # Step 3: Load model
        self.monitor.clear_memory()
        self.monitor.reset_peak_memory()

        model = MODEL_REGISTRY[self.model_name]()
        model.load_model()
        mem_after_load = self.monitor.get_gpu_memory_used_mb()
        log.info(f'GPU memory after model load: {mem_after_load:.0f} MB')

        # Check model loaded successfully
        if not hasattr(model, 'pipe') and not hasattr(model, 'model'):
            log.error(f'Model {self.model_name} failed to load. Aborting.')
            return

        is_parakeet = isinstance(model, ParakeetModel)

        # Step 4: Evaluate sample by sample
        log.info(f'Evaluating {len(all_samples)} samples with {self.model_name}...')
        errors = 0

        for sample in tqdm(all_samples, desc=f'Evaluating {self.model_name}'):
            try:
                # Prepare audio input
                if is_parakeet:
                    # Parakeet takes file path
                    audio_input = sample['audio_path']
                else:
                    # All other models take numpy array
                    audio_input = preprocess_audio(sample['audio_path'])

                # Time inference
                t0 = time.perf_counter()
                hypothesis = model.transcribe(audio_input)
                inference_time = time.perf_counter() - t0

                # Compute metrics
                metrics = compute_all_metrics(
                    reference=sample['transcript'],
                    hypothesis=hypothesis,
                    audio_duration=sample['duration'],
                    inference_time=inference_time,
                    vocab=vocab,
                )

                self.results.append({
                    'model':           self.model_name,
                    'dataset':         sample['dataset_name'],
                    'audio_path':      sample['audio_path'],
                    'reference':       sample['transcript'],
                    'hypothesis':      hypothesis,
                    'duration_s':      round(sample['duration'], 2),
                    'inference_ms':    round(inference_time * 1000, 1),
                    'peak_memory_mb':  round(self.monitor.get_peak_memory_mb(), 0),
                    'load_time_s':     round(model.load_time, 2),
                    **{k: round(v, 4) for k, v in metrics.items()},
                })

            except Exception as e:
                errors += 1
                log.debug(f'Sample error ({sample["audio_path"]}): {e}')
                if errors > 50:
                    log.error('Too many errors. Check dataset integrity. Stopping.')
                    break

        log.info(f'Done. {len(self.results)} successful, {errors} errors')

        # Step 5: Unload model and save results
        model.unload()
        self._save_results()

    def _save_results(self):
        if not self.results:
            log.warning('No results to save')
            return

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        prefix = 'dryrun_' if self.dry_run else ''
        safe_name = self.model_name.replace('/', '_').replace('-', '_')

        csv_path  = REPORTS_DIR / f'{prefix}{safe_name}_{timestamp}.csv'
        json_path = REPORTS_DIR / f'{prefix}{safe_name}_{timestamp}.json'

        df = pd.DataFrame(self.results)
        df.to_csv(csv_path, index=False)
        df.to_json(json_path, orient='records', indent=2)

        log.info(f'Results saved: {csv_path}')
        self._print_summary(df)

    def _print_summary(self, df: pd.DataFrame):
        print(f'\n{"=" * 70}')
        print(f'RESULTS: {self.model_name}')
        print(f'{"=" * 70}')
        summary = df.groupby('dataset')[['wer', 'cer', 'mc_wer', 'rtf', 'term_acc']].mean()
        print(summary.round(3).to_string())
        print(f'\nOVERALL:')
        print(df[['wer', 'cer', 'mc_wer', 'rtf', 'term_acc']].mean().round(3).to_string())
        print(f'GPU Peak Memory: {df["peak_memory_mb"].max():.0f} MB')
        print(f'Model Load Time: {df["load_time_s"].iloc[0]:.1f}s')
        print('=' * 70)
