"""
Voice AI Agent — Latency Tracker
=================================
Context-manager based latency tracking for each pipeline stage.
Records timing data for UI display and performance monitoring.
"""

import time
from contextlib import contextmanager
from utils.logger import get_logger

logger = get_logger("latency")


class LatencyTracker:
    """Tracks execution time for each pipeline stage."""

    def __init__(self):
        self.timings: dict[str, float] = {}
        self._order: list[str] = []

    @contextmanager
    def track(self, stage_name: str):
        """
        Context manager to time a pipeline stage.

        Usage:
            tracker = LatencyTracker()
            with tracker.track("stt"):
                result = transcribe(audio)
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.timings[stage_name] = elapsed
            if stage_name not in self._order:
                self._order.append(stage_name)
            logger.info("⏱️  %s completed in %.3fs", stage_name, elapsed)

    def get_total(self) -> float:
        """Get total elapsed time across all stages."""
        return sum(self.timings.values())

    def get_report(self) -> dict:
        """Get a formatted timing report preserving stage order."""
        report = {}
        for stage in self._order:
            if stage in self.timings:
                report[stage] = f"{self.timings[stage]:.3f}s"
        report["total"] = f"{self.get_total():.3f}s"
        return report

    def get_raw(self) -> dict[str, float]:
        """Get raw timing values in seconds."""
        return dict(self.timings)
