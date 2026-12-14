"""Read the prepared manifest and batch images for either scorer."""

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import warnings

import torch
from PIL import Image
from torchvision.transforms import functional as TF, InterpolationMode
from transformers import Qwen2VLImageProcessor

from .model import DOMAINS

DEFAULT_MANIFEST = Path('data/prepared/mixture.json')


@dataclass(frozen=True)
class Sample:
    path: Path
    domain: str
    image_id: str
    mos: float


def load_samples(manifest, split, datasets=None):
    manifest = Path(manifest)
    doc = json.loads(manifest.read_text())
    root = (manifest.parent / doc['image_root']).resolve()
    data = doc['datasets']
    names = list(data) if datasets is None else list(datasets)
    if not names or len(set(names)) != len(names):
        raise ValueError('Select at least one dataset, without duplicates')
    missing = set(names) - (set(data) & set(DOMAINS))
    if missing:
        raise ValueError(f'Unsupported or missing datasets in {manifest}: {sorted(missing)}')

    rows = []
    for domain in DOMAINS:
        if domain not in names:
            continue
        records = data[domain][split]
        if not records or len({r['image_id'] for r in records}) != len(records):
            raise ValueError(f'Empty split or duplicate image IDs in {domain}/{split}')
        for r in records:
            mos = float(r['mos'])
            if not 1 <= mos <= 10:
                raise ValueError(f"Invalid MOS for {domain}/{r['image_id']}")
            rows.append(Sample(root / r['image_path'], domain, r['image_id'], mos))
    return rows


def open_image(image):
    if isinstance(image, Image.Image):
        return image.convert('RGB')
    with Image.open(image) as source:
        return source.convert('RGB')


def edge_size(width, height, budget):
    tiles = budget // 32**2
    h = min(tiles, max(1, math.isqrt(tiles * height // width)))
    w = min(tiles // h, max(1, math.isqrt(tiles * width // height)))
    return h * 32, w * 32


class Preprocess:
    def __init__(self, spec):
        self.domains = spec['domains']
        self.max_pixels = spec['max_pixels']
        self.edge = spec['model_type'] == 'scorelens_edge'
        if not self.edge:
            self.processor = Qwen2VLImageProcessor(
                size={'shortest_edge': spec['min_pixels'], 'longest_edge': self.max_pixels},
                patch_size=16, temporal_patch_size=2, merge_size=2,
                image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5))

    def __call__(self, images, domains):
        if not images or len(images) != len(domains):
            raise ValueError('Specify one domain per image')
        if not set(domains) <= set(self.domains):
            raise ValueError(f'Checkpoint supports {self.domains}, got {sorted(set(domains))}')
        batch = {'domain_indices': torch.tensor([self.domains.index(d) for d in domains])}
        if self.edge:
            batch['pixel_values'] = torch.stack([TF.to_tensor(TF.resize(
                im, edge_size(*im.size, self.max_pixels), interpolation=InterpolationMode.BICUBIC))
                for im in images])
        else:
            batch.update(self.processor(images=images, return_tensors='pt'))
        return batch

    def train_batch(self, rows):
        images, kept = [], []
        for row in rows:
            try:
                images.append(open_image(row.path))
            except OSError as exc:
                if row.domain != 'ava' or 'truncated' not in str(exc).lower():
                    raise
                warnings.warn(f'Skipping truncated training image {row.path}', stacklevel=2)
                continue
            kept.append(row)
        if not kept:
            raise ValueError('Training batch contains no decodable images')
        batch = self(images, [row.domain for row in kept])
        batch['labels'] = torch.tensor([row.mos for row in kept], dtype=torch.float32)
        return batch

    def test_batch(self, items):
        indices, rows = zip(*items)
        return indices, self([open_image(r.path) for r in rows], [r.domain for r in rows])

    def test_batches(self, rows, size):
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            shape = None
            if self.edge:
                with Image.open(row.path) as im:
                    shape = edge_size(*im.size, self.max_pixels)
            groups[shape].append(i)
        return [ids[i:i + size] for ids in groups.values() for i in range(0, len(ids), size)]
