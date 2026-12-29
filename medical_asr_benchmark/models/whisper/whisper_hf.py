"""
HuggingFace Whisper models.
Covers: whisper-small, whisper-large-v3, whisper-large-v3-turbo, distil-large-v3.

WHY chunk_length_s=30
--------------------
Whisper's encoder takes exactly 30 seconds of mel spectrogram.
For audio longer than 30s, the pipeline splits into 30s chunks,
transcribes each, and joins. chunk_length_s=30 matches the model's
training context window for best accuracy.

WHY batch_size=16 on GPU
------------------------
When evaluating a dataset, the pipeline can process multiple 30s chunks
in parallel. batch_size=16 means 16 chunks are processed simultaneously
on the GPU, dramatically improving throughput.
On CPU, batch_size=1 is used (no parallelism benefit on CPU).

WARNING: max_new_tokens
-----------------------
The original code used max_new_tokens=128. This TRUNCATES transcripts
to 128 tokens (~90 words). For medical dictation that can be 200+ words,
this causes silent truncation and inflated WER. Fixed to 448 (Whisper's max).
"""

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from ..base_model import BaseASRModel
import numpy as np


class HFWhisperModel(BaseASRModel):
    def _load(self):
        torch_dtype = torch.float16 if self.device == 'cuda' else torch.float32

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        ).to(self.device)

        processor = AutoProcessor.from_pretrained(self.model_id)

        self.pipe = pipeline(
            'automatic-speech-recognition',
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            max_new_tokens=448,         # FIX: was 128, which truncates long medical dictation
            chunk_length_s=30,
            stride_length_s=5,          # FIX ADDED: 5s overlap between chunks reduces boundary errors
            batch_size=4 if self.device == 'cuda' else 1,
            torch_dtype=torch_dtype,
            device=0 if self.device == "cuda" else -1,
        )

    def transcribe(self, audio) -> str:
        """
        audio: numpy float32 array at 16kHz
        Returns uppercased transcript.
        """
        result = self.pipe(audio, generate_kwargs={'task': 'transcribe', 'language': 'english'})
        return result['text'].upper().strip()
