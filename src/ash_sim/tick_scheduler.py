"""Deterministic logic tick scheduler modeling 30 FPS normal and 20 FPS boss phases."""

from __future__ import annotations

import math
import random

from ash_core.config import TickRateConfig


class TickScheduler:
    """Computes integer logic frames and effective tick rates per combat phase."""

    def __init__(self, config: TickRateConfig | None = None) -> None:
        self._config = config or TickRateConfig()

    @property
    def config(self) -> TickRateConfig:
        return self._config

    def effective_fps(
        self,
        *,
        is_boss_phase: bool,
        rng: random.Random | None = None,
    ) -> int:
        """Return effective logic FPS for normal (30 FPS) vs boss (20 FPS) phases."""
        if not is_boss_phase:
            return self._config.normal_fps
        if self._config.enable_boss_frame_drop_jitter and rng is not None:
            low = min(self._config.jitter_min_fps, self._config.boss_fps)
            return rng.randint(low, self._config.boss_fps)
        return self._config.boss_fps

    def attack_interval_frames(
        self,
        base_interval_seconds: float,
        aspd_bonus: float = 0.0,
        *,
        is_boss_phase: bool = False,
    ) -> int:
        """Convert attack interval and ASPD into an integer logic-frame count.

        Follows Arknights frame-alignment semantics: effective interval =
        base_interval / (max(20, 100 + aspd_bonus) / 100), quantized to integer ticks.
        """
        if base_interval_seconds <= 0.0:
            msg = "base_interval_seconds must be positive"
            raise ValueError(msg)
        fps = self.effective_fps(is_boss_phase=is_boss_phase)
        effective_aspd = max(20.0, 100.0 + aspd_bonus)
        effective_seconds = base_interval_seconds * (100.0 / effective_aspd)
        return max(1, math.floor(effective_seconds * fps + 0.5))

    def is_targeting_scan_tick(self, tick_index: int) -> bool:
        """Return True on logic ticks where operators re-scan targets (default every 3 ticks)."""
        if tick_index < 0:
            msg = "tick_index must be non-negative"
            raise ValueError(msg)
        return tick_index % self._config.targeting_scan_interval_frames == 0

    def tick_duration_seconds(self, *, is_boss_phase: bool) -> float:
        """Return fixed delta-t in seconds for the current phase."""
        return 1.0 / float(self.effective_fps(is_boss_phase=is_boss_phase))
