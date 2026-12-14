"""Standalone local checkpoints shared by the command-line tools."""

import json
from pathlib import Path

from safetensors.torch import load_file, save_file

from .model import DOMAINS, SIX_DOMAINS, ScoreLens


def save_checkpoint(model, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(weights, path / 'model.safetensors')
    (path / 'config.json').write_text(json.dumps(model.spec, indent=2) + '\n')


def load_checkpoint(path, device):
    path = Path(path)
    spec = json.loads((path / 'config.json').read_text())
    domains = spec['domains']
    supported = SIX_DOMAINS if spec['model_type'] == 'scorelens_edge' else DOMAINS
    if not domains or len(set(domains)) != len(domains) or set(domains) - set(supported):
        raise ValueError(f'Invalid checkpoint domains: {domains}')
    if spec['model_type'] == 'scorelens':
        model = ScoreLens(spec)
    elif spec['model_type'] == 'scorelens_edge':
        from .edge import ScoreLensEdge
        model = ScoreLensEdge(spec)
    else:
        raise ValueError(f"Unsupported model_type: {spec['model_type']}")
    model.load_state_dict(load_file(path / 'model.safetensors'))
    return model.requires_grad_(False).to(device).eval()
