"""ScoreLens-Edge inference with the MobileCLIP2-S0 image encoder."""

import timm
from torch import nn

from .model import BINS


class ScoreLensEdge(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.backbone = timm.create_model('fastvit_mci0.apple_mclip2_dfndr2b', pretrained=False)
        self.domain_embedding = nn.Embedding(len(spec['domains']), 64)
        self.score_head = nn.Linear(512, BINS)

    def forward(self, pixel_values, domain_indices):
        x = self.backbone.stem(pixel_values)
        prompt = self.domain_embedding(domain_indices)[:, :, None, None]
        x = (x.float() + prompt).to(x.dtype)
        for stage in self.backbone.stages:
            x = stage(x)
        features = self.backbone.forward_head(self.backbone.final_conv(x))
        return {'logits': self.score_head(features).float()}
