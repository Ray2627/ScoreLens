"""Prepare ScoreLens training and test records from the original dataset archives."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tarfile
import tempfile
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile


DATA_DIR = Path(__file__).resolve().parent
SPLITS = DATA_DIR / "splits"
COUNTS = {
    "tad66k": (52248, 14079),
    "ava": (235598, 19930),
    "flickr": (35762, 4737),
    "koniq": (7058, 2010),
    "spaq": (8901, 2224),
    "kadid": (8125, 2000),
    "scut": (3300, 2200),
    "mebeauty": (1962, 250),
    "ic9600": (6720, 2880),
}
SIX_DOMAINS = ("tad66k", "ava", "flickr", "koniq", "spaq", "kadid")
NINE_COUNTS = {"ava": (235579, 19928), "koniq": (7058, 2015)}
AVA_TEST_LIST = "aesthetics_image_lists/generic_test.jpgl"
# Table 5 used the earlier AVA copy, which lacked 19 training and two test IDs.
AVA_TABLE5_EXCLUDED = {
    "52365", "104855", "148477", "310261", "398594", "430454", "444892",
    "567829", "638163", "848725", "953349", "953619", "953645", "953841",
    "953897", "953958", "954113", "954175", "954184", "277832", "953980",
}
KONIQ_LABELS = "koniq10k_distributions_sets.csv"
KONIQ_TEST_LABELS = "koniq10k_scores_and_distributions.csv"
SPAQ_LABELS = "Annotations/MOS and Image attribute scores.xlsx"


def unpack(archive_path, target, required=(), *, archive_folder=None, image_folder=None):
    if target.is_dir() and all((target / name).exists() for name in required):
        return target
    if not archive_path.is_file():
        raise FileNotFoundError(f"Place {archive_path.name} in {archive_path.parent}")
    print(f"Extracting {archive_path.name}", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=target.parent) as pending:
        base = Path(pending)
        extracted = base / (archive_folder or target.name)
        destination = base if archive_folder else extracted
        if archive_path.suffix == ".zip":
            with ZipFile(archive_path) as archive:
                archive.extractall(destination)
        else:
            with tarfile.open(archive_path, "r|gz", bufsize=1024 * 1024) as archive:
                archive.extractall(destination, filter="data")
        if image_folder:
            (extracted / image_folder).rename(extracted / "images")
        for name in required:
            if not (extracted / name).exists():
                raise FileNotFoundError(f"{archive_path.name} is missing {name}")

        # Publish complete directories, keeping the downloads beside them.
        if target == archive_path.parent:
            names = dict.fromkeys(Path(name).parts[0] for name in required)
            entries = [(extracted / name, target / name) for name in names]
        else:
            entries = [(extracted, target)]
        for entry, dest in entries:
            if not dest.exists():
                try:
                    entry.rename(dest)
                except OSError:
                    if not dest.exists():
                        raise
    for name in required:
        if not (target / name).exists():
            raise FileNotFoundError(f"Missing {target / name}")
    return target


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".write-", dir=path.parent) as temporary:
        pending = Path(temporary) / path.name
        pending.write_bytes(data)
        pending.replace(path)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def deqa_split(domain):
    return json.loads((SPLITS / f"{domain}.json").read_text(encoding="utf-8"))


def record(root, path, score, *, image_id=None, native_mos=None, ref_name=None):
    row = dict(image_id=image_id or path.name, image_path=path.relative_to(root).as_posix(), mos=score)
    if native_mos is not None:
        row["native_mos"] = native_mos
    if ref_name is not None:
        row["ref_name"] = ref_name
    return row


def image_path(folder, name):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Invalid image filename: {name!r}")
    path = folder / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing image: {path}")
    return path


def assert_ids(domain, rows, expected):
    ids = [row["image_id"] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError(f"{domain}: image IDs differ from the published split")


def prepare_tad66k(root):
    folder = root / "tad66k"
    labels = unpack(folder / "labels.zip", folder / "labels", ("merge/train.csv", "merge/test.csv"),
                    archive_folder="labels") / "merge"
    images = unpack(folder / "TAD66K.zip", folder / "images")
    return {
        split: [record(root, image_path(images, row["image"]), float(row["score"]))
                for row in csv_rows(labels / f"{split}.csv")]
        for split in ("train", "test")
    }


def restore_ava_jpeg(original):
    image = original.read_bytes()
    end_marker = b"\xff\xd9"
    if not image.endswith(end_marker):
        if hashlib.sha256(image).hexdigest() != (
            "2d4d777d24edcb580de387118ed696ef79d6ae8760e38e28806285241b3db2ee"
        ):
            raise ValueError("277832.jpg does not match the known AVA file")
        # Complete the known JPEG without changing the decoded pixels or the source archive.
        repaired = original.parent / "repaired" / original.name
        write_bytes(repaired, image + end_marker)
        return repaired
    return original


def prepare_ava(root, *, table5=False):
    folder = root / "ava"
    unpack(folder / "ava.tgz", folder, ("images", "AVA.txt", AVA_TEST_LIST),
           archive_folder="AVA_dataset", image_folder="ava_images")
    images = folder / "images"
    test_ids = (folder / AVA_TEST_LIST).read_text(encoding="utf-8").split()
    if len(test_ids) != len(set(test_ids)):
        raise ValueError("AVA test list has duplicate IDs")
    wanted = set(test_ids)
    repaired = None if table5 else restore_ava_jpeg(image_path(images, "277832.jpg"))
    train, test = [], {}
    with (folder / "AVA.txt").open(encoding="utf-8") as scores:
        for line in scores:
            fields = line.split()
            if len(fields) < 12 or not fields[1].isascii() or not fields[1].isdecimal():
                raise ValueError("Invalid vote row in AVA.txt")
            image_id = fields[1]
            if table5 and image_id in AVA_TABLE5_EXCLUDED:
                continue
            path = repaired if image_id == "277832" else images / f"{image_id}.jpg"
            if not path.is_file():
                continue
            votes = [int(value) for value in fields[2:12]]
            count = sum(votes)
            if min(votes) < 0 or count <= 0:
                continue
            score = sum(rating * frequency for rating, frequency in enumerate(votes, 1)) / count
            if image_id in wanted:
                # ArtiMuse reports the original AVA vote means to two decimal places.
                test[image_id] = record(root, path, score if table5 else round(score, 2),
                                        image_id=image_id)
            else:
                train.append(record(root, path, score, image_id=image_id))
    return {"train": train, "test": [test[image_id] for image_id in test_ids if image_id in test]}


def prepare_flickr(root):
    split_file = SPLITS / "flickr_aes_test.json"
    folder = root / "flickr"
    score_file = folder / "FLICKR-AES_image_score.txt"
    test_order = [Path(row["image"]).name for row in json.loads(split_file.read_text(encoding="utf-8"))]
    lines = score_file.read_text(encoding="utf-8-sig").splitlines()
    pairs = [line.rsplit(None, 1) for line in lines if line.strip()]
    scores = {name: float(value) for name, value in pairs}
    if len(scores) != len(pairs):
        raise ValueError("Flickr-AES score file has duplicate IDs")
    images = unpack(folder / "FLICKR-AES-001.zip", folder / "images", archive_folder="40K")
    test_ids = set(test_order)

    def flickr_record(name):
        native = scores[name]
        return record(root, image_path(images, name), 1. + (native - .2) * 9. / .8)

    return {
        "train": [flickr_record(name) for name in scores if name not in test_ids],
        "test": [flickr_record(name) for name in test_order],
    }


def prepare_koniq(root, *, table5=False):
    folder = root / "koniq"
    unpack(folder / "koniq10k.tgz", folder, ("images", KONIQ_LABELS, KONIQ_TEST_LABELS),
           archive_folder="koniq10k", image_folder="1024x768")
    # Table 1 uses mean votes for evaluation and the original z-score MOS for training.
    test_scores = {} if table5 else {
        row["image_name"]: float(row["MOS"]) for row in csv_rows(folder / KONIQ_TEST_LABELS)
    }
    test_ids = set() if table5 else set(deqa_split("koniq")["test"])
    mapping = {"training": "train", "validation": "validation", "test": "test"}
    records = {split: [] for split in mapping.values()}
    for row in csv_rows(folder / KONIQ_LABELS):
        name = row["image_name"]
        split = mapping[row["set"]]
        if split == "test" and not table5:
            if name not in test_ids:
                continue
            native = test_scores[name]
            score = 1 + 9 * (native - 1) / 4
        else:
            native = float(row["MOS"])
            score = 1 + 9 * native / 100
        path = image_path(folder / "images", name)
        records[split].append(record(root, path, score, native_mos=native))
    if not table5:
        assert_ids("KonIQ-10k test", records["test"], test_ids)
    if len(records["validation"]) != 1000:
        raise ValueError("KonIQ-10k: expected 1,000 validation records")
    return records


def spaq_scores(path):
    with ZipFile(path) as workbook:
        strings = ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))
        sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    shared = ["".join(node.itertext()) for node in strings]

    # The supplied workbook puts the filename and MOS in columns A and B.
    pairs = []
    for row in sheet.findall(".//{*}row"):
        columns = {}
        for cell in row.findall("{*}c"):
            column = cell.attrib["r"].rstrip("0123456789")
            if column in ("A", "B"):
                value = cell.findtext("{*}v")
                columns[column] = shared[int(value)] if cell.get("t") == "s" else value
        if set(columns) == {"A", "B"}:
            pairs.append((columns["A"], columns["B"]))
    if not pairs or pairs[0] != ("Image name", "MOS"):
        raise ValueError(f"Unexpected SPAQ score columns in {path}")
    return pairs[1:]


def prepare_spaq(root):
    folder = root / "spaq"
    unpack(folder / "spaq.tgz", folder, ("images", SPAQ_LABELS),
           archive_folder="SPAQ", image_folder="TestImage")
    test_ids = set(deqa_split("spaq")["test"])
    records = {"train": [], "test": []}
    for name, raw_score in spaq_scores(folder / SPAQ_LABELS):
        native = float(raw_score)
        split = "test" if name in test_ids else "train"
        records[split].append(record(root, image_path(folder / "images", name), 1 + 9 * native / 100,
                                     native_mos=native))
    assert_ids("SPAQ test", records["test"], test_ids)
    return records


def prepare_kadid(root):
    folder = root / "kadid"
    unpack(folder / "kadid10k.tgz", folder, ("images", "dmos.csv"), archive_folder="kadid10k")
    scores = {row["dist_img"]: row for row in csv_rows(folder / "dmos.csv")}
    records = {}
    references = {}
    for split, ids in deqa_split("kadid").items():
        rows = []
        for name in ids:
            row = scores[name]
            native = float(row["dmos"])
            rows.append(record(root, image_path(folder / "images", name), 1 + 9 * (native - 1) / 4,
                               native_mos=native, ref_name=row["ref_img"]))
        records[split] = rows
        references[split] = {row["ref_name"] for row in rows}
    if references["train"] & references["test"]:
        raise ValueError("KADID-10k: reference images overlap across splits")
    return records


def score_list(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                name, value = line.rsplit(None, 1)
                yield name, float(value)


def prepare_scut(root):
    folder = root / "scut"
    archive_folder = "SCUT-FBP5500_v2"
    split_dir = "train_test_files/split_of_60%training and 40%testing"
    unpack(folder / "SCUT-FBP5500_v2.1.zip", folder,
           ("images", f"{split_dir}/train.txt", f"{split_dir}/test.txt"),
           archive_folder=archive_folder, image_folder="Images")
    return {
        split: [record(root, image_path(folder / "images", name),
                       1 + 9 * (native - 1) / 4, native_mos=native)
                for name, native in score_list(folder / split_dir / f"{split}.txt")]
        for split in ("train", "test")
    }


def prepare_mebeauty(root):
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise ValueError("MEBeauty requires PyArrow. Run python -m pip install pyarrow.") from exc

    folder = root / "mebeauty"
    images = folder / "images"
    records = {}
    for split, shards in (("train", 3), ("validation", 1), ("test", 1)):
        expected_split = "val" if split == "validation" else split
        rows = []
        for index in range(shards):
            source = folder / f"{split}-{index:05d}-of-{shards:05d}.parquet"
            columns = ["image", "image_id", "beauty_score", "split"]
            for batch in parquet.ParquetFile(source).iter_batches(batch_size=32, columns=columns):
                for row in batch.to_pylist():
                    name = f"{row['image_id']}.jpg"
                    if row["split"] != expected_split or Path(name).name != name:
                        raise ValueError(f"Invalid MEBeauty record in {source}: {name!r}")
                    payload = row["image"]["bytes"]
                    if not payload:
                        raise ValueError(f"Missing MEBeauty image bytes for {name}")
                    path = images / name
                    if not path.is_file() or path.read_bytes() != payload:
                        write_bytes(path, payload)
                    native = float(row["beauty_score"])
                    rows.append(record(root, path, native, native_mos=native))
        records[split] = rows
    if len(records["validation"]) != 250:
        raise ValueError("MEBeauty: expected 250 validation records")
    return records


def prepare_ic9600(root):
    folder = root / "ic9600"
    images = folder / "images"
    archive = folder / "images.zip"
    archive_folder = None
    if not images.is_dir() and archive.is_file():
        with ZipFile(archive) as source:
            if any(name.startswith("images/") for name in source.namelist()):
                archive_folder = "images"
    unpack(archive, images, archive_folder=archive_folder)
    return {
        split: [record(root, image_path(images, name), 1 + 9 * native, native_mos=native)
                for name, native in score_list(folder / f"{split}.txt")]
        for split in ("train", "test")
    }


PREPARE_DATASET = {
    "tad66k": prepare_tad66k, "ava": prepare_ava, "flickr": prepare_flickr,
    "koniq": prepare_koniq, "spaq": prepare_spaq, "kadid": prepare_kadid,
    "scut": prepare_scut, "mebeauty": prepare_mebeauty, "ic9600": prepare_ic9600,
}


def validate(domain, splits, expected_counts):
    counts = tuple(len(splits[split]) for split in ("train", "test"))
    if counts != expected_counts:
        raise ValueError(f"{domain}: expected train/test counts {expected_counts}, got {counts}")
    seen = set()
    for split, rows in splits.items():
        for row in rows:
            key = row["image_id"]
            if key in seen:
                raise ValueError(f"{domain}: repeated image ID {key!r} in {split}")
            seen.add(key)
            score = row["mos"]
            if not math.isfinite(score) or not 1 <= score <= 10:
                raise ValueError(f"{domain}: score out of range for {key!r}")


def prepare(root, domains, *, table5=False):
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory not found: {root}")
    data = {}
    for domain in COUNTS:
        if domain not in domains:
            continue
        prepare_dataset = PREPARE_DATASET[domain]
        if table5 and domain in NINE_COUNTS:
            splits = prepare_dataset(root, table5=True)
            expected_counts = NINE_COUNTS[domain]
        else:
            splits = prepare_dataset(root)
            expected_counts = COUNTS[domain]
        validate(domain, splits, expected_counts)
        data[domain] = splits
        print(f"{domain}: " + ", ".join(f"{len(rows):,} {split}" for split, rows in splits.items()), flush=True)
    return {"data_fraction": 1.0, "subset_seed": 42, "datasets": data}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_DIR,
                        help="Directory with the downloaded archives or their extracted folders")
    parser.add_argument("--preset", choices=("six", "nine"), default="six",
                        help="Use the six-domain Table 1 or nine-domain Table 5 protocol (default: six)")
    parser.add_argument("--datasets", nargs="+", choices=list(COUNTS),
                        help="Datasets to prepare (default: all datasets in the preset)")
    parser.add_argument("--output-dir", type=Path, help="Directory for the generated mixture manifest")
    args = parser.parse_args()
    table5 = args.preset == "nine"
    preset_domains = tuple(COUNTS) if table5 else SIX_DOMAINS
    domains = args.datasets if args.datasets is not None else preset_domains
    if len(set(domains)) != len(domains):
        parser.error("Each dataset may be selected once")
    root = args.data_root.resolve()
    selected = tuple(domain for domain in COUNTS if domain in domains)
    output = args.output_dir
    if output is None:
        output = root / "prepared"
        if table5:
            output /= "nine"
        if selected != preset_domains:
            output /= "-".join(selected)
    filename = "mixture.json"
    try:
        image_root = Path(os.path.relpath(root, output.resolve())).as_posix()
        manifest = {"image_root": image_root, **prepare(root, selected, table5=table5)}
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".manifest-", dir=output) as temporary:
            pending = Path(temporary) / filename
            with pending.open("w", encoding="utf-8") as stream:
                json.dump(manifest, stream, separators=(",", ":"))
                stream.write("\n")
            pending.replace(output / filename)
    except (OSError, ValueError, KeyError, BadZipFile, tarfile.TarError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Wrote {(output / filename).resolve()}")


if __name__ == "__main__":
    main()
