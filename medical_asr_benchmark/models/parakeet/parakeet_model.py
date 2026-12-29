"""
NVIDIA Parakeet RNNT 1.1B — NeMo toolkit.

WHAT IS PARAKEET
----------------
Parakeet is NVIDIA's ASR model trained on 65,000 hours of English audio.
It uses a FastConformer encoder + RNNT decoder architecture.
State-of-art on many English ASR benchmarks (low WER, very fast on GPU).

WHY IT NEEDS A FILE PATH
------------------------
NeMo's model.transcribe() reads audio from disk using its own preprocessing.
Unlike HF/faster-whisper which accept numpy arrays, NeMo expects file paths.
This is why the runner passes audio_path instead of audio_array for Parakeet.

INSTALLATION
------------
NeMo is a large package (~2GB). Uncomment in the install cell to use Parakeet.
On Kaggle, Parakeet works best on P100/A100 GPU (Parakeet 1.1B needs ~5GB VRAM).
"""

import logging
from ..base_model import BaseASRModel

log = logging.getLogger(__name__)


class ParakeetModel(BaseASRModel):
    def __init__(self):
        super().__init__('nvidia/parakeet-rnnt-1.1b')

    def _load(self):
        try:
            import nemo.collections.asr as nemo_asr
            self.model = nemo_asr.models.EncDecRNNTBPEModel.from_pretrained(
                model_name=self.model_id
            ).to(self.device)
            self.model.eval()
        except ImportError:
            log.warning(
                'NeMo not installed. Parakeet will be skipped. '
                'To enable: uncomment NeMo install in cell 1.'
            )
            self.model = None
        except Exception as e:
            log.error(f'Parakeet load failed: {e}')
            self.model = None

    def transcribe(self, audio_path: str) -> str:
        """
        audio_path: path to 16kHz WAV file (not numpy array)
        """
        if not self.model:
            return ''  # Graceful skip
        try:
            results = self.model.transcribe([audio_path])
            # NeMo returns list of hypotheses; [0] is the best hypothesis
            text = results[0] if isinstance(results[0], str) else results[0][0]
            return text.upper().strip()
        except Exception as e:
            log.warning(f'Parakeet transcribe error: {e}')
            return ''
