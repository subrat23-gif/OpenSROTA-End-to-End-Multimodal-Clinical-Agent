"""
Qwen3-ASR — Alibaba's ASR model.

STATUS (as of mid-2025):
Qwen3-ASR was announced but HuggingFace inference support is not yet fully stabilised.
This implementation tries to load it via transformers and gracefully skips if unavailable.

When Qwen3-ASR becomes publicly available on HuggingFace with a standard
AutoModelForSpeechSeq2Seq interface, this class will work automatically.
Update model_id to the correct HF repo when it is published.
"""

import logging
from ..base_model import BaseASRModel

log = logging.getLogger(__name__)

# Update this when Qwen3-ASR is officially published on HuggingFace
QWEN_ASR_MODEL_ID = 'Qwen/Qwen3-ASR-1.7B'  # placeholder — verify on HF hub


class QwenASRModel(BaseASRModel):
    def __init__(self):
        super().__init__(QWEN_ASR_MODEL_ID)
        self.pipe = None

    def _load(self):
        try:
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
            torch_dtype = torch.float16 if self.device == 'cuda' else torch.float32
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.model_id,
                torch_dtype=torch_dtype
            ).to(self.device)
            processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
            self.pipe = pipeline(
                'automatic-speech-recognition',
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                device=self.device,
            )
            log.info('Qwen3-ASR loaded successfully')
        except Exception as e:
            log.warning(f'Qwen3-ASR not available: {e}. Will return empty strings.')
            self.pipe = None

    def transcribe(self, audio) -> str:
        if not self.pipe:
            return ''  # Graceful skip — benchmark continues without it
        try:
            result = self.pipe(audio, generate_kwargs={'task': 'transcribe'})
            return result['text'].upper().strip()
        except Exception as e:
            log.warning(f'Qwen3-ASR transcribe error: {e}')
            return ''
