<h1 align="center">ScoreLens: Unified Image Scoring via Domain Conditioning</h1>

<p align="center"><a href="https://arxiv.org/abs/2612.18041">arXiv</a> · <a href="https://huggingface.co/Ray2627/ScoreLens">Hugging Face</a> · <a href="data/README.md">Data preparation</a> · <a href="#main-results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="README.zh.md">中文</a></p>

ScoreLens uses a domain prompt to select how an image is scored. **ScoreLens (357.6M)** and its distilled counterpart, **ScoreLens-Edge (11.43M)**, each cover six image aesthetics and quality benchmarks with a single checkpoint. **ScoreLens-9D** extends coverage to nine benchmarks by adding facial attractiveness and image complexity.

## Main results

Table 1 reports PLCC / SRCC on each dataset. Higher is better, and **bold** marks the best result for each metric.

| Method (venue) | Params. | TAD66K | AVA | Flickr-AES | KonIQ-10k | SPAQ | KADID-10k | Ckpts. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q-Align (separate) (ICML ’24) | 8.2B | .531 / .501 | .817 / .822 | .818 / .798 | .941 / .940 | .933 / .930 | .918 / .919 | 6 |
| Q-Align (joint) (ICML ’24) | 8.2B | — | .819 / .822 | — | .947 / .940 | .933 / .931 | .945 / .945 | 1 |
| ArtiMuse (CVPR ’26) | 8B | .543 / .510 | .826 / .827 | .837 / .814 | — | — | — | 3 |
| RvTC (Qwen2-VL-2B) (WACV ’26) | 2.2B | .5507 / .5157 | .842 / .843 | .8349 / .8144 | .9166 / .9090 | .9250 / .9223 | .9306 / .9282 | 6 |
| RED-Aes-7B (AVA) (ECCV ’26) | ≈8.3B | .4830 / .4914‡ | **.8457** / .8226 | .7028 / .6926‡ | — | — | — | 1 |
| DeQA-Score (CVPR ’25) | 8.2B | — | — | — | .957 / .944 | .938 / .934 | .955 / .953 | 1 |
| Q-Scorer (F-loss) (AAAI ’26) | ≈8.2B | — | — | — | .961 / .951 | .938 / .935 | **.963** / **.961** | 1 |
| Charm (CVPR ’25) | 21.53M | .488 / .458 | .779 / .777 | — | .944 / .930 | .919 / .915 | — | 4 |
| SHDIQA (CVPR ’25) | 24.2M | — | — | — | .948 / .937 | .934 / .930 | .940 / .937 | 3 |
| FGAesQ (CVPR ’26) | 86.3M | .455 / .423‡ | .781 / .770 | — | — | — | — | 1 |
| PPA (CVPR ’26) | ≈150M | .525 / .490 | .739 / .737 | — | .935 / .918 | .935 / .934 | .924 / .920 | 1 |
| **ScoreLens-Edge** | 11.43M | .5400 / .5103 | .7976 / .7980 | .8258 / .7997 | .9477 / .9345 | .9354 / .9317 | .9129 / .9118 | 1 |
| **ScoreLens** | **357.6M** | **.5588** / **.5262** | .8434 / **.8452** | **.8402** / **.8182** | **.9636** / **.9545** | **.9396** / **.9364** | .9533 / .9494 | **1** |

Params. is the parameter count per checkpoint. Ckpts. counts the checkpoints used to obtain each row. A dash indicates an unreported result. ‡ marks evaluation without fine-tuning on the target dataset. Baseline scores follow the original papers’ protocols. For RvTC, we use the published AVA result and our reproductions on the other five datasets.

## Checkpoints

| Model | Parameters | Domains | Download |
| --- | ---: | ---: | --- |
| ScoreLens | 357.6M | 6 | [Hugging Face](https://huggingface.co/Ray2627/ScoreLens/tree/main/ScoreLens) |
| ScoreLens-9D | 357.6M | 9 | [Hugging Face](https://huggingface.co/Ray2627/ScoreLens/tree/main/ScoreLens-9D) |
| ScoreLens-Edge | 11.43M | 6 | [Hugging Face](https://huggingface.co/Ray2627/ScoreLens/tree/main/ScoreLens-Edge) |

Each checkpoint supports offline inference and evaluation. See the [Hugging Face model card](https://huggingface.co/Ray2627/ScoreLens#scores-and-evaluation) for individual checkpoint results.

## Quick start

Use Python 3.11. From the repository root, install the dependencies and download all three checkpoints.

```bash
python -m pip install -r requirements.txt
hf download Ray2627/ScoreLens --local-dir checkpoints
```

To download only the six-domain ScoreLens model, use this download command instead.

```bash
hf download Ray2627/ScoreLens --include "ScoreLens/*" --include "LICENSE" --local-dir checkpoints
```

Replace `photo.jpg` with the path to a local image. Load ScoreLens once and switch domains to assess both aesthetics and technical quality.

```python
from scorelens import Scorer

model = Scorer()
aesthetics = model.score("photo.jpg", domain="ava")
quality = model.score("photo.jpg", domain="koniq")
```

You can also score an image from the command line. All three models return scores on a 1–10 scale.

```bash
python predict.py --image photo.jpg --domain ava
python predict.py --checkpoint checkpoints/ScoreLens-9D --image photo.jpg --domain ic9600
python predict.py --checkpoint checkpoints/ScoreLens-Edge --image photo.jpg --domain koniq
```

Available domains are `tad66k`, `ava`, and `flickr` for aesthetics, and `koniq`, `spaq`, and `kadid` for quality. ScoreLens-9D also supports `scut` and `mebeauty` for facial attractiveness and `ic9600` for image complexity. Use `--device` to select a CPU or GPU.

## Evaluation

Follow the [data preparation guide](data/README.md) to download the datasets and generate `data/prepared/mixture.json`. The commands below report PLCC and SRCC for each dataset and their unweighted means across datasets.

```bash
python evaluate.py
python evaluate.py --checkpoint checkpoints/ScoreLens-Edge
```

For ScoreLens-9D, follow the [nine-domain data guide](data/README.md#additional-datasets-for-nine-domain-training) to prepare the nine-domain manifest.

```bash
python evaluate.py --checkpoint checkpoints/ScoreLens-9D --manifest data/prepared/nine/mixture.json
```

Use `--datasets ava koniq` to evaluate just AVA and KonIQ. If you prepared only those two datasets, pass their `mixture.json` directly.

```bash
python evaluate.py --manifest data/prepared/ava-koniq/mixture.json
```

To save per-image scores and labels alongside the metrics, add `--output results.json --save-predictions`.

## Train ScoreLens

Follow the [data preparation guide](data/README.md) to generate `data/prepared/mixture.json`. This file lists image paths, scores, and dataset splits. By default, `train.py` reads the training split from this file.

Pass your local [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) directory to `--base` to initialize the visual encoder. The six-domain recipe trains for two epochs on two BF16-capable GPUs with an effective batch size of 16.

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --base /path/to/Qwen3-VL-2B-Instruct \
  --manifest data/prepared/mixture.json \
  --output outputs/scorelens

python evaluate.py --checkpoint outputs/scorelens
```

The LoRA rank is 64, with alpha 128 and dropout 0.05. The learning rate is 5e-5 for LoRA and the domain prompts, and 1e-3 for the shared scoring head. On one GPU, gradient accumulation maintains the same effective batch size.

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --base /path/to/Qwen3-VL-2B-Instruct --output outputs/single-gpu
```

To train on AVA and KonIQ, add `--datasets ava koniq`. If you prepared only those datasets, set `--manifest data/prepared/ava-koniq/mixture.json`.

### Nine-domain ScoreLens

Prepare the three additional datasets using the [data guide](data/README.md). The nine-domain run jointly trains the visual encoder on the six original domains, facial attractiveness (`scut`, `mebeauty`), and image complexity (`ic9600`) with the same LoRA settings.

```bash
python data/prepare.py --preset nine

torchrun --standalone --nproc_per_node=2 train.py \
  --base /path/to/Qwen3-VL-2B-Instruct \
  --manifest data/prepared/nine/mixture.json \
  --output outputs/scorelens-nine

python evaluate.py --checkpoint outputs/scorelens-nine \
  --manifest data/prepared/nine/mixture.json

python predict.py --checkpoint outputs/scorelens-nine --image photo.jpg --domain ic9600
```

Evaluation reports per-domain PLCC and SRCC. `Mean (6)` averages the original six domains under the Table 5 protocol, and `Mean` averages all nine.

## License

[Apache 2.0](LICENSE) covers the code in this repository and the weights for ScoreLens and ScoreLens-9D. The [Apple AMLR license](https://huggingface.co/Ray2627/ScoreLens/blob/main/ScoreLens-Edge/LICENSE) restricts ScoreLens-Edge weights to non-commercial research.

## Citation

```bibtex
@misc{lei2026scorelens,
  title         = {{ScoreLens}: Unified Image Scoring via Domain Conditioning},
  author        = {Haotian Lei and RuiZhe Jiang and Kaixuan Wang and Yang Weng},
  year          = {2026},
  eprint        = {2612.18041},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.18041}
}
```
