"""
GPU memory and hardware monitoring.

WHY TRACK GPU MEMORY
--------------------
Peak GPU memory consumption determines which models can be deployed on
which hardware:
  - Edge device (Jetson Nano): 4 GB VRAM → only whisper-small
  - Workstation T4 (Kaggle): 16 GB → all models except very large
  - Hospital server (A100): 40 GB → any model

Tracking this in the benchmark makes the report actionable.
"""

import gc
import logging
import torch
import platform
import psutil

log = logging.getLogger(__name__)

try:
    import pynvml
    pynvml.nvmlInit()
    _PYNVML_AVAILABLE = True
except Exception:
    _PYNVML_AVAILABLE = False


class HardwareMonitor:
    def __init__(self):
        self.has_gpu = torch.cuda.is_available()
        self._handle = None
        if self.has_gpu and _PYNVML_AVAILABLE:
            try:
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception as e:
                log.warning(f'NVML handle unavailable: {e}')

    def get_gpu_memory_used_mb(self) -> float:
        """Current GPU memory used in MB. Returns 0 if no GPU."""
        if not self.has_gpu:
            return 0.0
        if self._handle:
            try:
                info = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                return info.used / (1024 ** 2)
            except Exception:
                pass
        # Fallback: use PyTorch's memory tracker
        return torch.cuda.memory_allocated() / (1024 ** 2)

    def get_peak_memory_mb(self) -> float:
        """Peak GPU memory since last reset, from PyTorch's allocator."""
        if not self.has_gpu:
            return 0.0
        return torch.cuda.max_memory_allocated() / (1024 ** 2)

    def reset_peak_memory(self):
        """Reset PyTorch peak memory counter before each model benchmark."""
        if self.has_gpu:
            torch.cuda.reset_peak_memory_stats()

    def clear_memory(self):
        """Free unreferenced objects and clear GPU cache."""
        gc.collect()
        if self.has_gpu:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def get_system_info():

        return {
            "cpu": platform.processor(),
            "cores": psutil.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total/(1024**3),2),}
