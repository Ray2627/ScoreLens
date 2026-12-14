# Data preparation

[简体中文](README.zh.md)

Download the files for the datasets you want to use.

| Dataset | Download link | Required files | Labels and splits |
| --- | --- | --- | --- |
| TAD66K | [Authors’ GitHub][tad] | `TAD66K.zip`<br>`labels.zip` | `labels.zip` contains the scores and splits in `labels/merge/train.csv` and `labels/merge/test.csv`. |
| AVA | [PyIQA][pyiqa] | `ava.tgz` | Includes the images, original votes, and test list. |
| Flickr-AES | [Authors’ GitHub][flickr] | `FLICKR-AES-001.zip`<br>`FLICKR-AES_image_score.txt` | Scores are in the TXT file. The repository includes the [test list](splits/flickr_aes_test.json) from [ArtiMuse][artimuse]. |
| KonIQ-10k | [PyIQA][pyiqa] | `koniq10k.tgz` | Use the 1024×768 images, the original training split, and the [DeQA-Score test list][koniq-split]. |
| SPAQ | [PyIQA][pyiqa] | `spaq.tgz` | Scores are in `Annotations/MOS and Image attribute scores.xlsx`. Use the [DeQA-Score test list][spaq-split]. |
| KADID-10k | [PyIQA][pyiqa] | `kadid10k.tgz` | Use scores from `dmos.csv` and the [DeQA-Score train and test lists][kadid-split]. |

The DeQA-Score split files are included in [`splits/`](splits/).

## Place the downloaded files

Create one directory per dataset under `data/` and place its downloads there as shown below. The `data/prepare.py` script extracts the archives.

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

## Prepare the training data

Run the following command from the repository root with Python 3.11.

```bash
python data/prepare.py
```

The script automatically extracts the images and annotations from the archives. Each dataset’s images go in `<dataset>/images/`, with its annotations and splits alongside that directory. The `data/prepared/mixture.json` file records their paths, scores, and splits. Each `image_path` is relative to the data root, which defaults to `data/`. For example, an AVA path is `ava/images/953980.jpg`. `image_root` gives the path from the manifest directory to the data root.

After preparing all six datasets, check for these paths.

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

To prepare a subset, pass the dataset names after `--datasets`. The command below processes only AVA and KonIQ and writes `data/prepared/ava-koniq/mixture.json`.

```bash
python data/prepare.py --datasets ava koniq
```

The available names are `tad66k`, `ava`, `flickr`, `koniq`, `spaq`, and `kadid`. Use `--data-root PATH` for files in a different location. The script runs offline.

## Additional datasets for nine-domain training

Download the following files alongside the six datasets above.

| Dataset | Download link | Required files | Labels and splits |
| --- | --- | --- | --- |
| SCUT-FBP5500 | [Authors’ GitHub][scut] | `SCUT-FBP5500_v2.1.zip` | Use the official 60/40 train/test split included in the archive. |
| MEBeauty | [Author’s Hugging Face][mebeauty] | Sign in, accept the access terms, and download the five Parquet files under `data/full/`. | Use `beauty_score` and the fixed train, validation, and test splits. |
| IC9600 | [Authors’ GitHub][ic9600] | `images.zip`, `train.txt`, and `test.txt` from the linked Google Drive folder. | Use the scores and splits in `train.txt` and `test.txt`. |

Place the additional files in these directories.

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

Install PyArrow to read the MEBeauty Parquet files, then run the nine-domain preset from the repository root.

```bash
python -m pip install pyarrow
python data/prepare.py --preset nine
```

The script extracts the images, reads the published scores and splits, and writes `data/prepared/nine/mixture.json` for training and evaluation.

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
