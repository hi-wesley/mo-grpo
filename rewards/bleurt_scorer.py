from typing import List

import numpy as np
import torch
from bleurt_pytorch import (
    BleurtConfig,
    BleurtForSequenceClassification,
    BleurtTokenizer,
)


class BleurtScorer:
    """
    BLEURT scorer using the PyTorch port lucadiliello/BLEURT-20.

    Install once:
        pip install git+https://github.com/lucadiliello/bleurt-pytorch.git

    This class returns one BLEURT-like score per (reference, candidate) pair.
    """

    def __init__(
        self,
        model_name: str = "lucadiliello/BLEURT-20",
        device: str | None = None,
    ):
        # Decide device (GPU if available, else CPU)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load config, model and tokenizer from Hugging Face
        self.config = BleurtConfig.from_pretrained(model_name)
        self.model = BleurtForSequenceClassification.from_pretrained(
            model_name, config=self.config
        ).to(self.device)
        self.model.eval()

        self.tokenizer = BleurtTokenizer.from_pretrained(model_name)

    @torch.no_grad()
    def score(self, references: List[str], candidates: List[str]) -> np.ndarray:
        """
        Compute BLEURT scores for batches of (reference, candidate) pairs.

        Args:
            references: list of reference strings
            candidates: list of candidate strings

        Returns:
            np.ndarray of shape [N] with BLEURT scores (float32).
        """
        assert len(references) == len(candidates)
        batch_size = 16
        all_scores: list[float] = []

        for i in range(0, len(references), batch_size):
            refs = references[i : i + batch_size]
            cands = candidates[i : i + batch_size]

            # Recommended usage: (candidate, reference)
            inputs = self.tokenizer(
                cands,
                refs,
                padding="longest",
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            outputs = self.model(**inputs)
            logits = outputs.logits.squeeze(-1)  # [B] or [B,1] -> [B]

            all_scores.extend(logits.cpu().tolist())

        return np.asarray(all_scores, dtype="float32")
