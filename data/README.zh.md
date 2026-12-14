# 数据准备

[English](README.md)

按下表下载所需数据集的文件。

| 数据集 | 下载链接 | 需要下载的文件 | 标签和划分 |
| --- | --- | --- | --- |
| TAD66K | [作者 GitHub][tad] | `TAD66K.zip`<br>`labels.zip` | `labels.zip` 内的 `labels/merge/train.csv` 和 `labels/merge/test.csv` 提供划分和评分。 |
| AVA | [PyIQA][pyiqa] | `ava.tgz` | 包内含图片、原始投票记录和测试名单。 |
| Flickr-AES | [作者 GitHub][flickr] | `FLICKR-AES-001.zip`<br>`FLICKR-AES_image_score.txt` | 评分在 TXT。仓库附带 [ArtiMuse][artimuse] 的[测试名单](splits/flickr_aes_test.json)。 |
| KonIQ-10k | [PyIQA][pyiqa] | `koniq10k.tgz` | 使用 1024×768 版本的图片和原始训练划分，测试名单来自 [DeQA-Score][koniq-split]。 |
| SPAQ | [PyIQA][pyiqa] | `spaq.tgz` | 评分在 `Annotations/MOS and Image attribute scores.xlsx`。测试名单来自 [DeQA-Score][spaq-split]。 |
| KADID-10k | [PyIQA][pyiqa] | `kadid10k.tgz` | 用 `dmos.csv` 中的评分和 [DeQA-Score 的训练、测试划分][kadid-split]。 |

DeQA-Score 的划分文件已放在 [`splits/`](splits/) 中。

## 放置下载文件

在 `data/` 下为每个数据集建一个目录，按下图放入该数据集的下载文件。`data/prepare.py` 会自动解压。

```text
data/
├── tad66k/
│   ├── TAD66K.zip
│   └── labels.zip
├── ava/
│   └── ava.tgz
├── flickr/
│   ├── FLICKR-AES-001.zip
│   └── FLICKR-AES_image_score.txt
├── koniq/
│   └── koniq10k.tgz
├── spaq/
│   └── spaq.tgz
└── kadid/
    └── kadid10k.tgz
```

## 准备训练数据

使用 Python 3.11，在仓库根目录运行下面的命令。

```bash
python data/prepare.py
```

脚本会自动解压压缩包里的图片和标注。每个数据集的图片统一放在 `<数据集>/images/`，标注和划分放在同一数据集目录内。`data/prepared/mixture.json` 记录图片路径、评分和划分。`image_path` 相对于数据根目录，默认是 `data/`，例如 `ava/images/953980.jpg`。`image_root` 记录从清单所在目录到数据根目录的相对路径。

处理完六个数据集后，可以核对以下路径。

```text
data/
├── tad66k/
│   ├── images/
│   └── labels/
│       └── merge/
├── ava/
│   ├── images/
│   └── AVA.txt
├── flickr/
│   ├── images/
│   └── FLICKR-AES_image_score.txt
├── koniq/
│   ├── images/
│   └── koniq10k_distributions_sets.csv
├── spaq/
│   ├── images/
│   └── Annotations/
├── kadid/
│   ├── images/
│   └── dmos.csv
└── prepared/
    └── mixture.json
```

只准备部分数据集时，用 `--datasets` 指定名称。下面的命令只处理 AVA 和 KonIQ，生成 `data/prepared/ava-koniq/mixture.json`。

```bash
python data/prepare.py --datasets ava koniq
```

可选名称为 `tad66k`、`ava`、`flickr`、`koniq`、`spaq` 和 `kadid`。数据在其他目录时，传入 `--data-root PATH`。预处理可离线运行。

## 九域训练所需的额外数据

准备好前面的六个数据集后，再下载下表中的文件。

| 数据集 | 下载链接 | 需要下载的文件 | 标签和划分 |
| --- | --- | --- | --- |
| SCUT-FBP5500 | [作者 GitHub][scut] | `SCUT-FBP5500_v2.1.zip` | 使用包内的官方 60/40 训练和测试划分。 |
| MEBeauty | [作者 Hugging Face][mebeauty] | 登录并接受访问条款后，下载 `data/full/` 下的 5 个 Parquet 文件。 | 使用 `beauty_score` 和作者固定的训练、验证、测试划分。 |
| IC9600 | [作者 GitHub][ic9600] | 从作者页面链接的 Google Drive 下载 `images.zip`、`train.txt` 和 `test.txt`。 | 使用 `train.txt` 和 `test.txt` 里的评分及划分。 |

按下面的目录树放置这三个数据集的文件。

```text
data/
├── scut/
│   └── SCUT-FBP5500_v2.1.zip
├── mebeauty/
│   ├── train-00000-of-00003.parquet
│   ├── train-00001-of-00003.parquet
│   ├── train-00002-of-00003.parquet
│   ├── validation-00000-of-00001.parquet
│   └── test-00000-of-00001.parquet
└── ic9600/
    ├── images.zip
    ├── train.txt
    └── test.txt
```

安装 PyArrow 以读取 MEBeauty 的 Parquet 文件，然后在仓库根目录运行九域预处理。

```bash
python -m pip install pyarrow
python data/prepare.py --preset nine
```

脚本会解压图片、读取作者的评分和划分，并生成训练与评测共用的 `data/prepared/nine/mixture.json`。

```text
data/
├── scut/
│   ├── images/
│   └── train_test_files/
├── mebeauty/
│   └── images/
├── ic9600/
│   ├── images/
│   ├── train.txt
│   └── test.txt
└── prepared/
    └── nine/
        └── mixture.json
```

[tad]: https://github.com/woshidandan/TANet-image-aesthetics-and-quality-assessment
[flickr]: https://github.com/alanspike/personalizedImageAesthetics
[artimuse]: https://github.com/thunderbolt215/ArtiMuse
[pyiqa]: https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets
[koniq-split]: https://huggingface.co/datasets/zhiyuanyou/Data-DeQA-Score/blob/main/KONIQ/metas/split.json
[spaq-split]: https://huggingface.co/datasets/zhiyuanyou/Data-DeQA-Score/blob/main/SPAQ/metas/split.json
[kadid-split]: https://huggingface.co/datasets/zhiyuanyou/Data-DeQA-Score/blob/main/KADID10K/metas/split.json
[scut]: https://github.com/HCIILAB/SCUT-FBP5500-Database-Release
[mebeauty]: https://huggingface.co/datasets/dr-irina-lebedeva/MEBeauty-Facial-Beauty-Prediction
[ic9600]: https://github.com/tinglyfeng/IC9600#ic9600-dataset
