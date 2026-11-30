"""Download, validate, and prepare the Inconel 718 FEM temperature data."""
import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

import numpy as np


DATA_SHA256 = "1ca2bc90cc20c08f91590cf14e9b216d4107ce00124b2cea176637766b5cb68e"
VALID = (3, 8, 13, 18, 23, 28)
TEST = (5, 10, 15, 20, 25)
TRAIN = tuple(i for i in range(31) if i not in VALID + TEST)
SCALE = np.array([40, 10, 6, 3], dtype=np.float32)
HOT = 1000.0
DATA_URL = (
    "https://media.githubusercontent.com/media/hsleecri/MaterialAgnosticTempPred/"
    "main/FEM_data/Inconel718_%288220%2C435%2C11.4%29/data/data.npy"
)


CSV_COLUMNS = (
    {"x", "xmm", "xcoordinatemm", "xcoordinate"},
    {"y", "ymm", "ycoordinatemm", "ycoordinate"},
    {"z", "zmm", "zcoordinatemm", "zcoordinate"},
    {"t", "time", "times", "ts", "timesec", "timeseconds"},
    {"T", "tk", "temp", "tempk", "tempkelvin", "temperature", "temperaturek", "temperaturekelvin"},
)
DATASET_COLUMNS = ("x_mm", "y_mm", "z_mm", "time_s", "temperature_K")


def csv_columns(header):
    """Allow familiar unit-bearing headers and distinguish t (time) from T (temperature)."""
    cleaned = [
        name.strip() if name.strip() in {"t", "T"} else
        "".join(char.lower() for char in name if char.isalnum())
        for name in header
    ]
    columns = []
    for expected, aliases in zip(DATASET_COLUMNS, CSV_COLUMNS):
        matches = [i for i, name in enumerate(cleaned) if name in aliases]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one column for {expected}; found {len(matches)}. CSV headers: {header!r}. "
                "Use millimeters, seconds, and kelvin."
            )
        columns.append(matches[0])
    return columns


def read_temperature_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        first = next((row for row in reader if any(field.strip() for field in row)), None)
        if first is None:
            raise ValueError(f"The CSV is empty: {path}")
        try:
            [float(value) for value in first]
        except ValueError:
            columns = csv_columns(first)
        else:
            if len(first) != len(DATASET_COLUMNS):
                raise ValueError("A headerless CSV needs exactly five columns in x, y, z, time, temperature order.")
            columns = range(len(DATASET_COLUMNS))
            stream.seek(0)
        return np.loadtxt(stream, delimiter=",", usecols=columns, ndmin=2, comments=None, quotechar='"')


def arrange_snapshots(raw):
    # Preserve the original within-snapshot order when every frame already shares that order.
    count, nodes = 31, 88_939
    if raw.shape != (count * nodes, 5) or not np.isfinite(raw).all():
        raise ValueError(f"Expected {count * nodes:,} finite rows and five columns, got {raw.shape}.")
    rounded_times = np.rint(raw[:, 3] * 10)
    if (np.any(rounded_times < 0) or np.any(rounded_times >= count)
            or not np.allclose(raw[:, 3], rounded_times / 10, rtol=0, atol=1e-6)):
        raise ValueError("Expected 31 snapshots from 0.0 s to 3.0 s in steps of 0.1 s.")
    time_ids = rounded_times.astype(np.intp)
    if not np.all(np.bincount(time_ids, minlength=count) == nodes):
        raise ValueError(f"Expected {nodes:,} nodes at each of the 31 times.")
    if np.any(time_ids[1:] < time_ids[:-1]):
        raw = raw[np.argsort(time_ids, kind="stable")]
    frames = raw.reshape(count, nodes, 5)
    reference = frames[0, :, :3]
    if not (np.allclose(reference.min(axis=0), 0, rtol=0, atol=1e-6)
            and np.allclose(reference.max(axis=0), SCALE[:3], rtol=0, atol=1e-5)):
        raise ValueError("Expected x/y/z coordinates in mm on the 40 × 10 × 6 mm plate.")
    if len(np.unique(reference, axis=0)) != nodes:
        raise ValueError("The first snapshot contains duplicate grid nodes.")
    xyz = reference.astype(np.float32)
    temperature = np.empty((count, nodes), dtype=np.float32)
    sorted_ref = None
    for i, frame in enumerate(frames):
        positions = frame[:, :3]
        if np.array_equal(positions, reference):
            temperature[i] = frame[:, 4]
            continue
        if sorted_ref is None:
            ref_order = np.lexsort(reference.T[::-1])
            sorted_ref = reference[ref_order]
        order = np.lexsort(positions.T[::-1])
        if not np.array_equal(positions[order], sorted_ref):
            raise ValueError(f"Snapshot {i / 10:.1f} s uses a different grid. Export consistent coordinate precision.")
        temperature[i, ref_order] = frame[order, 4]
    return xyz, temperature


def download_dataset(path):
    if path.suffix.lower() != ".npy":
        raise ValueError("The published download is a NumPy file. Use an .npy destination.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".download", delete=False) as stream:
        partial = Path(stream.name)
    try:
        urlretrieve(DATA_URL, partial)
        with partial.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != DATA_SHA256:
                raise ValueError("Downloaded dataset checksum differs from the published NumPy file.")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def load_scan(path, download=False):
    """Load coordinates, temperature snapshots, and the source file checksum."""
    path = Path(path)
    if download and not path.exists():
        download_dataset(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. Check the path supplied with --data.")
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    extension = path.suffix.lower()
    if extension == ".csv":
        raw = read_temperature_csv(path)
    elif extension == ".npy":
        if checksum != DATA_SHA256:
            raise ValueError("Dataset checksum differs from the published Inconel 718 NumPy file.")
        raw = np.load(path, allow_pickle=False, mmap_mode="r")
    else:
        raise ValueError(f"Expected a .csv or .npy file, got {path.name}.")
    xyz, temperature = arrange_snapshots(raw)
    return xyz, temperature, checksum


def split_labels(xyz, temperatures, budget, seed):
    rng = np.random.default_rng(seed)
    selected = {i: rng.permutation(len(xyz))[:budget] for i in TRAIN}
    y = np.concatenate([temperatures[i, idx] for i, idx in selected.items()])
    means = float(np.mean(y, dtype=np.float64)), float(np.std(y, dtype=np.float64))
    x = np.concatenate([coordinates(xyz[idx], i) for i, idx in selected.items()])
    return selected, x, y, means


def coordinates(xyz, i):
    return np.column_stack((xyz, np.full(len(xyz), i / 10, np.float32))) / SCALE


def inverse_scale(temperature, scaling):
    mean, std = scaling
    return temperature * std + mean


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data.npy"))
    parser.add_argument("--download", action="store_true", help="Download the published .npy if missing.")
    args = parser.parse_args(argv)
    xyz, temperature, checksum = load_scan(args.data, args.download)
    print(f"Source: {args.data}")
    print(f"Snapshots: {len(temperature)} | Nodes per snapshot: {len(xyz):,}")
    print(f"Temperature: {temperature.min():.2f} to {temperature.max():.2f} K")
    print(f"Snapshot split: {len(TRAIN)} training | {len(VALID)} validation | {len(TEST)} test")
    print(f"SHA-256: {checksum}")


if __name__ == "__main__":
    main()
