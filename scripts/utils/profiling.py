#!/usr/bin/env python3
"""
Lap timer for profiling loop sections (evaluate_rig.py --profile).

    timer.start()           # at the top of each loop iteration
    ...                     # region A
    timer.lap("region_a")   # charges the time since the previous start/lap to "region_a"

GPU work is asynchronous, so a plain wall-clock timer would charge kernels to whichever later line waits for them.
With ``sync_cuda`` every start/lap first synchronizes CUDA, so time lands in the section that launched the work. That
adds a little overhead, which is why profiling is opt-in.
"""
import time
from collections import defaultdict

import torch


class LapTimer:
    def __init__(self, enabled: bool, sync_cuda: bool = True):
        self.enabled = enabled
        self.sync_cuda = sync_cuda and torch.cuda.is_available()
        self.totals: dict[str, float] = defaultdict(float)
        self.counts: dict[str, int] = defaultdict(int)
        self._t = None
        return

    def _now(self) -> float:
        if self.sync_cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def start(self) -> None:
        if self.enabled:
            self._t = self._now()
        return

    def lap(self, name: str) -> None:
        if not self.enabled or self._t is None:
            return
        now = self._now()
        self.totals[name] += now - self._t
        self.counts[name] += 1
        self._t = now
        return

    def report(self, title: str) -> str:
        """Table sorted by total time: section, total s, share of the timed total, calls, ms per call."""
        if not self.enabled or not self.totals:
            return ""
        total = sum(self.totals.values())
        lines = [f"[PROFILE]: {title} (timed total {total:.1f} s)",
                 f"  {'section':<24}{'total s':>10}{'share':>8}{'calls':>9}{'ms/call':>10}"]  # fmt: skip
        for name, t in sorted(self.totals.items(), key=lambda kv: -kv[1]):
            n = self.counts[name]
            lines.append(f"  {name:<24}{t:>10.2f}{100 * t / total:>7.1f}%{n:>9}{1000 * t / n:>10.2f}")
        return "\n".join(lines)

    def as_dict(self, prefix: str) -> dict[str, float]:
        """Flat {"<prefix>/<section>_s": total} for logging (h5 attrs / metrics.json)."""
        return {f"{prefix}/{name}_s": t for name, t in self.totals.items()}
