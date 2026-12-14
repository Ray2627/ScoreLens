"""Domain-conditioned Qwen3-VL visual scorer."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

SIX_DOMAINS = ('tad66k', 'ava', 'flickr', 'koniq', 'spaq', 'kadid')
DOMAINS = SIX_DOMAINS + ('scut', 'mebeauty', 'ic9600')
BINS = 51


def expected_score(logits):
    centers = torch.linspace(1, 10, BINS, device=logits.device)
    return (logits.float().softmax(-1) * centers).sum(-1)


def score_loss(logits, targets):
    position = ((targets.float() - 1) * (BINS - 1) / 9).clamp(0, BINS - 1)
    lower = position.floor().long()
    upper = (lower + 1).clamp(max=BINS - 1)
    fraction = position - lower
    logp = logits.float().log_softmax(-1)
    left = logp.gather(1, lower[:, None]).squeeze(1)
    right = logp.gather(1, upper[:, None]).squeeze(1)
    ce = -((1 - fraction) * left + fraction * right).mean()
    return ce + F.mse_loss(expected_score(logits), targets.float())


def visual_weights(base):
    state = {}
    prefix = 'model.visual.'
    for shard in sorted(Path(base).glob('*.safetensors')):
        with safe_open(shard, framework='pt', device='cpu') as f:
            for key in f.keys():
                if key.startswith(prefix) and not key.startswith(prefix + 'deepstack_merger_list.'):
                    state[key[len(prefix):]] = f.get_tensor(key)
    if not state:
        raise ValueError(f'No Qwen3-VL visual weights in {base}')
    return state


class ScoreLens(nn.Module):
    accepts_loss_kwargs = False

    @classmethod
    def from_base(cls, base, domains=SIX_DOMAINS, seed=42):
        config = AutoConfig.from_pretrained(str(base), local_files_only=True)
        if config.model_type != 'qwen3_vl':
            raise ValueError('Expected a local Qwen3-VL-2B-Instruct directory')
        vision = config.vision_config
        vision.deepstack_visual_indexes = []
        spec = dict(model_type='scorelens', domains=list(domains), seed=seed,
                    vision_config=vision.to_dict(), min_pixels=65536, max_pixels=524288,
                    lora_rank=64, lora_alpha=128, lora_dropout=0.05)
        return cls(spec, base)

    def __init__(self, spec, base=None):
        super().__init__()
        self.spec = spec
        vision = Qwen3VLVisionConfig.from_dict(spec['vision_config'])
        vision._attn_implementation = 'sdpa'
        self.merge_area = vision.spatial_merge_size ** 2
        tower = Qwen3VLVisionModel(vision).bfloat16()
        if base is not None:
            tower.load_state_dict(visual_weights(base))
        seed = spec['seed']
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.backbone = get_peft_model(tower, LoraConfig(
                r=spec['lora_rank'], lora_alpha=spec['lora_alpha'],
                lora_dropout=spec['lora_dropout'], target_modules='all-linear', bias='none'))
        self.score_head = nn.Linear(vision.out_hidden_size, BINS)
        nn.init.normal_(self.score_head.weight, std=0.02, generator=torch.Generator().manual_seed(seed))
        nn.init.zeros_(self.score_head.bias)
        rng = torch.Generator().manual_seed(seed + 1000)
        rows = [DOMAINS.index(d) for d in spec['domains']]
        embeddings = torch.randn(max(rows) + 1, vision.hidden_size, generator=rng)[rows] * 0.02
        self.domain_embedding = nn.Embedding.from_pretrained(embeddings, freeze=False)

    def forward(self, pixel_values, image_grid_thw, domain_indices, labels=None):
        sizes = image_grid_thw.prod(-1)
        offsets = self.domain_embedding(domain_indices).repeat_interleave(sizes, dim=0)

        def inject(_module, args):
            hidden = args[0]
            return ((hidden.float() + offsets).to(hidden.dtype), *args[1:])

        # The first block receives patch embeddings after position encoding.
        block = self.backbone.get_base_model().blocks[0]
        handle = block.register_forward_pre_hook(inject)
        try:
            tokens = self.backbone(pixel_values, grid_thw=image_grid_thw).pooler_output
        finally:
            handle.remove()
        chunks = tokens.split((sizes // self.merge_area).tolist())
        features = torch.stack([chunk.float().mean(0) for chunk in chunks])
        raw = self.score_head(features).float()
        result = {'logits': raw}
        if labels is not None:
            result['loss'] = score_loss(raw, labels)
        return result
