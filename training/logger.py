"""Training logger — TensorBoard + console output."""

import os
import time
from collections import defaultdict

import numpy as np

try:
    from torch.utils.tensorboard import SummaryWriter
    TB_AVAILABLE = True
except ImportError:
    TB_AVAILABLE = False


class TrainLogger:
    """Unified logger for all PEARL-Nav training stages."""

    def __init__(self, log_dir: str, tag: str = ""):
        self.log_dir  = log_dir
        self.tag      = tag
        self._buffer  = defaultdict(list)
        self._step    = 0
        self._t0      = time.time()

        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir) if TB_AVAILABLE else None
        if not TB_AVAILABLE:
            print("[Logger] TensorBoard not available — console only.")

    def record(self, key: str, value: float):
        """Buffer a scalar value."""
        self._buffer[key].append(float(value))

    def dump(self, step: int = None):
        """Write buffered averages to TensorBoard + print summary."""
        if step is not None:
            self._step = step

        means = {k: float(np.mean(v)) for k, v in self._buffer.items() if v}
        elapsed = time.time() - self._t0

        # TensorBoard
        if self.writer:
            for k, v in means.items():
                self.writer.add_scalar(k, v, self._step)

        # Console
        parts = [f"step={self._step:6d}", f"t={elapsed:.0f}s"]
        for k, v in sorted(means.items()):
            parts.append(f"{k}={v:.4f}")
        print("[" + self.tag + "] " + " | ".join(parts))

        self._buffer.clear()
        self._step += 1
        return means

    def log_image(self, tag: str, img_tensor, step: int = None):
        if self.writer:
            s = step if step is not None else self._step
            self.writer.add_image(tag, img_tensor, s)

    def close(self):
        if self.writer:
            self.writer.close()
