"""Task-outcome verification APIs for single or vector environments."""

from .outcome import verify_report
from .vectorized import (VerificationBatchResult, outcome_report_from_reset,
                         verify_episode, verify_episode_batch, verify_outcome_batch)

__all__ = [
    "VerificationBatchResult", "verify_report", "outcome_report_from_reset",
    "verify_episode", "verify_episode_batch", "verify_outcome_batch",
]
