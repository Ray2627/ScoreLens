"""Load a local ScoreLens or ScoreLens-Edge checkpoint for image scoring."""

import torch

from .checkpoint import load_checkpoint
from .data import Preprocess, open_image
from .model import expected_score


DEFAULT_CHECKPOINT = 'checkpoints/ScoreLens'


class Scorer:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, device=None):
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = torch.device(device)
        self.model = load_checkpoint(checkpoint, self.device)
        self.preprocess = Preprocess(self.model.spec)
        self.domains = tuple(self.preprocess.domains)

    @torch.inference_mode()
    def predict_batch(self, batch):
        inputs = {key: value.to(self.device, non_blocking=True) for key, value in batch.items()}
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.preprocess.edge and self.device.type == 'cuda'):
            logits = self.model(**inputs)['logits']
        return expected_score(logits)

    def score(self, image, domain):
        """Score a file path or PIL image under one trained domain, on a 1–10 scale."""
        return self.predict_batch(self.preprocess([open_image(image)], [domain])).item()
