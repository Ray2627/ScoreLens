<h1 align="center">ScoreLens：基于域条件的统一图像评分</h1>

<p align="center"><a href="https://arxiv.org/abs/2612.18041">arXiv</a> · <a href="https://huggingface.co/Ray2627/ScoreLens">Hugging Face</a> · <a href="data/README.zh.md">数据准备</a> · <a href="#主要结果">主要结果</a> · <a href="#快速开始">快速开始</a> · <a href="README.md">English</a></p>

ScoreLens 通过域提示切换图像评分标准。**ScoreLens（357.6M）** 和蒸馏得到的 **ScoreLens-Edge（11.43M）** 各用一套权重即可覆盖六个图像美学与质量评分基准。**ScoreLens-9D** 进一步支持人脸吸引力和图像复杂度评分，共覆盖九个基准。

## 主要结果

论文表 1 给出各数据集的 PLCC / SRCC。两项指标均越高越好，**粗体**标出每项指标的最高值。

| 方法（会议） | 参数量 | TAD66K | AVA | Flickr-AES | KonIQ-10k | SPAQ | KADID-10k | 权重套数 |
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

参数量按单套权重计算，权重套数指得到该行结果所用的模型数量。横线表示未报告，‡ 表示在目标数据集上未经微调直接评测。基线沿用各论文的评测协议。RvTC 的 AVA 成绩引自原论文，其余五项为我们的复现结果。

## 模型权重

| 模型 | 参数量 | 评分域数量 | 下载 |
| --- | ---: | ---: | --- |
| ScoreLens | 357.6M | 6 | [Hugging Face](https://huggingface.co/Ray2627/ScoreLens/tree/main/ScoreLens) |
| ScoreLens-9D | 357.6M | 9 | [Hugging Face](https://huggingface.co/Ray2627/ScoreLens/tree/main/ScoreLens-9D) |
| ScoreLens-Edge | 11.43M | 6 | [Hugging Face](https://huggingface.co/Ray2627/ScoreLens/tree/main/ScoreLens-Edge) |

每套权重均可独立用于离线推理和评测。单个模型的实测结果见 [Hugging Face 模型卡](https://huggingface.co/Ray2627/ScoreLens#scores-and-evaluation)。

## 快速开始

使用 Python 3.11，在仓库根目录安装依赖并下载全部三套权重。

```bash
python -m pip install -r requirements.txt
hf download Ray2627/ScoreLens --local-dir checkpoints
```

如果只需要六域主模型，将上面的下载命令替换为以下命令。

```bash
hf download Ray2627/ScoreLens --include "ScoreLens/*" --include "LICENSE" --local-dir checkpoints
```

将 `photo.jpg` 换成本地图片路径。加载一次 ScoreLens，切换域提示即可分别评价同一张照片的美感和成像质量。

```python
from scorelens import Scorer

model = Scorer()
aesthetics = model.score("photo.jpg", domain="ava")
quality = model.score("photo.jpg", domain="koniq")
```

也可以通过命令行评分。三个模型的输出分数均在 1–10 之间。

```bash
python predict.py --image photo.jpg --domain ava
python predict.py --checkpoint checkpoints/ScoreLens-9D --image photo.jpg --domain ic9600
python predict.py --checkpoint checkpoints/ScoreLens-Edge --image photo.jpg --domain koniq
```

美学评分可选 `tad66k`、`ava` 和 `flickr`，质量评分可选 `koniq`、`spaq` 和 `kadid`。ScoreLens-9D 还支持人脸吸引力评分（`scut`、`mebeauty`）和图像复杂度评分（`ic9600`）。可用 `--device` 指定 CPU 或 GPU。

## 评测

按[数据准备说明](data/README.zh.md)下载数据并生成 `data/prepared/mixture.json`。以下命令输出各数据集的 PLCC、SRCC 及跨数据集的等权均值。

```bash
python evaluate.py
python evaluate.py --checkpoint checkpoints/ScoreLens-Edge
```

评测 ScoreLens-9D 时，请按[九域数据准备说明](data/README.zh.md#九域训练所需的额外数据)生成九域数据清单。

```bash
python evaluate.py --checkpoint checkpoints/ScoreLens-9D --manifest data/prepared/nine/mixture.json
```

可加 `--datasets ava koniq` 只评测 AVA 和 KonIQ。如果只准备了这两个数据集，直接指定对应的 `mixture.json` 即可。

```bash
python evaluate.py --manifest data/prepared/ava-koniq/mixture.json
```

如需同时保存逐图预测分数和标签，可加 `--output results.json --save-predictions`。

## 训练 ScoreLens

按[数据准备说明](data/README.zh.md)生成 `data/prepared/mixture.json`。这个文件记录图片路径、评分和数据划分。`train.py` 默认读取这个文件，只使用其中的训练集。

通过 `--base` 指定本地 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) 目录，用它初始化视觉编码器。六域配置在两张支持 BF16 的 GPU 上训练两轮，有效 batch size 为 16。

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --base /path/to/Qwen3-VL-2B-Instruct \
  --manifest data/prepared/mixture.json \
  --output outputs/scorelens

python evaluate.py --checkpoint outputs/scorelens
```

LoRA 的 rank 为 64、alpha 为 128、dropout 为 0.05。LoRA 和域提示的学习率为 5e-5，共享评分头的学习率为 1e-3。单卡训练会通过梯度累积保持相同的有效 batch size。

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --base /path/to/Qwen3-VL-2B-Instruct --output outputs/single-gpu
```

要从完整数据中只选 AVA 和 KonIQ 训练，加上 `--datasets ava koniq`。如果只预处理了这两个数据集，指定 `--manifest data/prepared/ava-koniq/mixture.json` 即可。

### 九域 ScoreLens

按[数据准备说明](data/README.zh.md)准备三个新增数据集。九域主模型沿用六域的 LoRA 配置，在原六域、人脸吸引力（`scut`、`mebeauty`）和图像复杂度（`ic9600`）上联合训练。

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

评测逐域输出 PLCC 和 SRCC。`Mean (6)` 是按论文表 5 划分计算的原六域均值，`Mean` 是全部九域的均值。

## 许可证

本仓库的代码及两个主模型（ScoreLens、ScoreLens-9D）的权重采用 [Apache 2.0](LICENSE) 许可证。ScoreLens-Edge 的权重遵循 [Apple AMLR](https://huggingface.co/Ray2627/ScoreLens/blob/main/ScoreLens-Edge/LICENSE)，仅限非商业科研用途。

## 引用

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
