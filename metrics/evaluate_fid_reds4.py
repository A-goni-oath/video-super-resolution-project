"""Compute canonical FID for all configured methods on 400 REDS4 frames."""
import os as _release_os

from pathlib import Path
import argparse
import csv
import json
import hashlib

import cv2
import torch
from torch.utils.data import Dataset
import torch_fidelity

from evaluate_reds4 import DATA_ROOT, METHODS, SEQUENCES, method_dir, list_pngs


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
OUTPUT_DIR = PROJECT / "metrics" / "fid_results_REDS4"
CACHE_DIR = PROJECT / "metrics" / "fid_cache"


# torch-fidelity 0.3.0 predates PyTorch 2.6, where torch.load changed its
# default to weights_only=True. Its locally generated FID cache contains NumPy
# statistics, so explicitly retain the legacy loader behavior for this trusted
# cache and the official torch-fidelity Inception checkpoint.
_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)


torch.load = _torch_load_compat


class ImagePathDataset(Dataset):
    """torch-fidelity dataset returning RGB uint8 CHW tensors."""

    def __init__(self, paths):
        self.paths = list(paths)
        if len(self.paths) != 400:
            raise ValueError(f"Expected 400 images, found {len(self.paths)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = cv2.imread(str(self.paths[index]), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Failed to read {self.paths[index]}")
        if image.shape != (720, 1280, 3):
            raise ValueError(f"Unexpected image shape {image.shape}: {self.paths[index]}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(image.transpose(2, 0, 1).copy()).to(torch.uint8)


def collect_gt_paths():
    paths = []
    for sequence in SEQUENCES:
        sequence_paths = list_pngs(DATA_ROOT / "val_sharp" / sequence)
        if len(sequence_paths) != 100:
            raise ValueError(f"GT REDS {sequence}: expected 100, found {len(sequence_paths)}")
        paths.extend(sequence_paths)
    return paths


def collect_method_paths(method):
    paths = []
    for sequence in SEQUENCES:
        sequence_paths = list_pngs(method_dir(method, sequence))
        if len(sequence_paths) != 100:
            raise ValueError(
                f"{method} REDS {sequence}: expected 100, found {len(sequence_paths)}"
            )
        paths.extend(sequence_paths)
    return paths


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def content_cache_name(label, paths):
    """Invalidate FID statistics whenever ordered input bytes change."""
    digest = hashlib.sha256()
    for path in paths:
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        digest.update(b'\x00FRAME\x00')
    return f'REDS4_400_{label}_{digest.hexdigest()[:24]}'


def main():
    args = parse_args()
    output_dir = args.output_dir
    methods = tuple(args.methods) if args.methods else METHODS
    output_dir.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    gt_dataset = ImagePathDataset(collect_gt_paths())
    gt_cache_name = content_cache_name('GT', gt_dataset.paths)
    rows = []

    for method in methods:
        print(f"\nComputing FID: {method} vs REDS4 GT (400 images)", flush=True)
        method_dataset = ImagePathDataset(collect_method_paths(method))
        metrics = torch_fidelity.calculate_metrics(
            input1=method_dataset,
            input2=gt_dataset,
            cuda=torch.cuda.is_available(),
            batch_size=16,
            fid=True,
            isc=False,
            kid=False,
            ppl=False,
            feature_extractor="inception-v3-compat",
            feature_layer_fid="2048",
            cache=True,
            cache_root=str(CACHE_DIR),
            input1_cache_name=content_cache_name(method, method_dataset.paths),
            input2_cache_name=gt_cache_name,
            verbose=True,
        )
        fid = float(metrics[torch_fidelity.KEY_METRIC_FID])
        rows.append(
            {
                "method": method,
                "image_count": 400,
                "fid": fid,
            }
        )
        print(f"{method}: FID={fid:.6f}", flush=True)

    csv_path = output_dir / "fid_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["method", "image_count", "fid"])
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "protocol": {
            "sequences": list(SEQUENCES),
            "images_per_method": 400,
            "reference": "REDS4 ground truth (400 frames)",
            "implementation": "torch-fidelity 0.3.0",
            "feature_extractor": "inception-v3-compat",
            "feature_layer": "2048",
            "input_color": "RGB uint8",
            "direction": "lower is better",
            "warning": "FID estimates from only 400 correlated video frames have high sampling uncertainty.",
        },
        "results": rows,
    }
    json_path = output_dir / "fid_summary.json"
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    print("\nFID results", flush=True)
    print("=" * 52, flush=True)
    for row in rows:
        print(f"{row['method']:25s} | FID {row['fid']:.6f}", flush=True)
    print(f"CSV:  {csv_path}", flush=True)
    print(f"JSON: {json_path}", flush=True)


if __name__ == "__main__":
    main()
