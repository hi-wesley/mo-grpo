from typing import List
import numpy as np

from bleurt import score as bleurt_score


class BleurtScorer:
    """
    Thin wrapper around BLEURT scorer.

    BLEURT is used in the paper as the main translation-quality metric. :contentReference[oaicite:9]{index=9}
    """

    def __init__(self, checkpoint_path: str):
        # checkpoint_path: directory with BLEURT ckpt, e.g. "BLEURT-20"
        self.scorer = bleurt_score.BleurtScorer(checkpoint_path)

    def score(self, references: List[str], candidates: List[str]) -> np.ndarray:
        assert len(references) == len(candidates)
        scores = self.scorer.score(references=references, candidates=candidates)
        return np.asarray(scores, dtype="float32")
