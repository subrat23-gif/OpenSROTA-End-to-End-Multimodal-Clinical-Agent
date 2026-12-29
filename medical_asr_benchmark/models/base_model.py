"""
Abstract base class for all ASR models.

Every model in this benchmark:
1. Inherits from BaseASRModel
2. Implements _load() to load model weights
3. Implements transcribe(audio) -> str
4. Gets load_time and device automatically

WHY AN ABSTRACT BASE CLASS
---------------------------
Without it, the runner would need if/elif logic for each model type.
With it, the runner treats all models identically: model.load_model(); model.transcribe(audio).
Adding a new model = create a new subclass. No changes to the runner.
"""

import gc
import time
import logging
from abc import ABC, abstractmethod

import torch

log = logging.getLogger(__name__)


class BaseASRModel(ABC):
    def __init__(self, model_id: str):
        self.model_id = model_id
        self.load_time = 0.0

        # Auto-detect device
        # FIX vs original: use 'cuda' string consistently, not torch.device object,
        # because faster-whisper and NeMo expect string device names.
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu')

    def load_model(self):
        """Load model weights and record load time."""
        log.info(f'Loading {self.model_id} on {self.device}...')
        t0 = time.perf_counter()
        self._load()
        self.load_time = time.perf_counter() - t0
        log.info(f'Loaded in {self.load_time:.1f}s')

    @abstractmethod
    def _load(self):
        """Load model weights. Implemented by each subclass."""

    @abstractmethod
    def transcribe(self, audio) -> str:
        """
        Transcribe audio and return text.

        Args:
            audio: numpy float32 array at 16kHz (most models)
                   OR audio file path (Parakeet requires path)

        Returns:
            Transcribed text as UPPERCASE string
        """

    def unload(self):
        """Free GPU memory. Call between model benchmarks."""
        for attr in ('model', 'pipe'):
            if hasattr(self, attr):
                delattr(self, attr)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log.info(f'Unloaded {self.model_id}')
