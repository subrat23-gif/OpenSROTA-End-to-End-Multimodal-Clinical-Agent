"""
faster-whisper models (CTranslate2 backend).

WHY faster-whisper IS FASTER THAN HF WHISPER
--------------------------------------------
faster-whisper uses CTranslate2, which:
  1. Quantises weights to int8 (on CPU) or float16 (on GPU)
     → smaller model in memory, faster matrix multiplications
  2. Uses CPU/GPU kernels optimised for inference (not training)
  3. Supports beam search with less memory allocation

Result: same accuracy as OpenAI whisper, 4x faster, 4x less memory.

WHY condition_on_previous_text=False
-------------------------------------
When True, the model uses the previous segment's transcript as context for
the next segment. This can help continuity but can also cause 'hallucination loops'
where an error in one segment contaminates all subsequent segments.
For benchmarking (where we want per-segment accuracy), False is safer.
"""

from faster_whisper import WhisperModel
from ..base_model import BaseASRModel


class FasterWhisperModel(BaseASRModel):
    def __init__(self, model_size: str):
        # model_id for faster-whisper is just the size string ('medium', 'large-v3')
        super().__init__(f'faster-whisper-{model_size}')
        self.model_size = model_size

    def _load(self):
        compute_type = ("float16" if self.device == "cuda" else "int8")
        self.model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=compute_type,
        )

    def transcribe(self, audio) -> str:
        """
        audio: numpy float32 array at 16kHz
        faster-whisper accepts numpy arrays directly.
        """
        segments, info = self.model.transcribe(
            audio,
            beam_size=5,
            language='en',
            condition_on_previous_text=False,
            vad_filter=True,                  # FIX ADDED: skip silence, faster + fewer hallucinations
            vad_parameters={'min_silence_duration_ms': 500},
        )
        # segments is a generator — must consume it to get text
        # FIX vs original: calling list() on the generator is correct.
        # The original joined directly which works, but this is clearer.
        text = ' '.join(seg.text.strip() for seg in segments)
        return text.upper().strip()
