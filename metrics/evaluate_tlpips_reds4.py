"""Compute TecoGAN-style temporal LPIPS (tLP) on REDS4.

tLP_t = |LPIPS(GT_{t-1}, GT_t) - LPIPS(SR_{t-1}, SR_t)|.
The official TecoGAN code reports tLP * 100 as tLP100; both scales are saved.
"""
import os as _release_os

from pathlib import Path
import argparse
import csv
import json

import lpips
import numpy as np
import torch
from PIL import Image

from evaluate_reds4 import DATA_ROOT, METHODS, SEQUENCES, method_dir, list_pngs


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
OUTPUT_DIR = PROJECT / "metrics" / "tlpips_results_REDS4"
BATCH_SIZE = 2


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def list_sequence(folder):
    files = list_pngs(folder)
    if len(files) != 100:
        raise ValueError(f"Expected 100 PNG files in {folder}, found {len(files)}")
    return files


def load_tensor(path, device):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (1280, 720):
            raise ValueError(f"Expected RGB 1280x720 image: {path}")
        array = np.asarray(image, dtype=np.uint8).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1).float()
    return (tensor / 127.5 - 1.0).to(device)


def consecutive_lpips(model, files, device):
    values = []
    for start in range(1, len(files), BATCH_SIZE):
        indices = list(range(start, min(start + BATCH_SIZE, len(files))))
        previous = torch.stack([load_tensor(files[i - 1], device) for i in indices])
        current = torch.stack([load_tensor(files[i], device) for i in indices])
        with torch.inference_mode():
            distances = model(previous, current).reshape(-1).detach().cpu().numpy()
        values.extend(float(value) for value in distances)
    if len(values) != 99:
        raise RuntimeError(f"Expected 99 LPIPS pair distances, got {len(values)}")
    return np.asarray(values, dtype=np.float64)


def summarize(values):
    return {
        "pair_count": int(len(values)),
        "tlpips_mean": float(np.mean(values)),
        "tlpips_std": float(np.std(values)),
        "tlpips_x100_mean": float(np.mean(values) * 100.0),
        "tlpips_x100_std": float(np.std(values) * 100.0),
    }


def main():
    args = parse_args()
    output_dir = args.output_dir
    methods = tuple(args.methods) if args.methods else METHODS
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"tLPIPS device: {device}", flush=True)
    model = lpips.LPIPS(net="alex", version="0.1").to(device).eval()

    gt_pair_distances = {}
    for sequence in SEQUENCES:
        print(f"Reference temporal LPIPS / REDS {sequence}", flush=True)
        gt_files = list_sequence(DATA_ROOT / "val_sharp" / sequence)
        gt_pair_distances[sequence] = consecutive_lpips(model, gt_files, device)

    per_pair_rows = []
    per_sequence_rows = []
    overall_rows = []

    for method in methods:
        all_values = []
        for sequence in SEQUENCES:
            print(f"tLPIPS: {method} / REDS {sequence}", flush=True)
            sr_files = list_sequence(method_dir(method, sequence))
            sr_distances = consecutive_lpips(model, sr_files, device)
            gt_distances = gt_pair_distances[sequence]
            tlpips_values = np.abs(gt_distances - sr_distances)
            all_values.extend(tlpips_values.tolist())

            for pair_index, (gt_distance, sr_distance, value) in enumerate(
                zip(gt_distances, sr_distances, tlpips_values), start=1
            ):
                per_pair_rows.append(
                    {
                        "method": method,
                        "sequence": sequence,
                        "previous_frame": pair_index - 1,
                        "current_frame": pair_index,
                        "gt_consecutive_lpips": float(gt_distance),
                        "sr_consecutive_lpips": float(sr_distance),
                        "tlpips": float(value),
                        "tlpips_x100": float(value * 100.0),
                    }
                )
            per_sequence_rows.append(
                {
                    "method": method,
                    "sequence": sequence,
                    **summarize(tlpips_values),
                }
            )

        overall_rows.append(
            {
                "method": method,
                **summarize(np.asarray(all_values, dtype=np.float64)),
            }
        )

    pair_fields = [
        "method",
        "sequence",
        "previous_frame",
        "current_frame",
        "gt_consecutive_lpips",
        "sr_consecutive_lpips",
        "tlpips",
        "tlpips_x100",
    ]
    summary_fields = [
        "method",
        "sequence",
        "pair_count",
        "tlpips_mean",
        "tlpips_std",
        "tlpips_x100_mean",
        "tlpips_x100_std",
    ]
    overall_fields = [field for field in summary_fields if field != "sequence"]

    with (output_dir / "per_pair_tlpips.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=pair_fields)
        writer.writeheader()
        writer.writerows(per_pair_rows)
    with (output_dir / "per_sequence_tlpips_summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(per_sequence_rows)
    with (output_dir / "overall_396pairs_tlpips_summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=overall_fields)
        writer.writeheader()
        writer.writerows(overall_rows)

    payload = {
        "protocol": {
            "sequences": list(SEQUENCES),
            "pairs_per_method": 396,
            "formula": "abs(LPIPS(GT[t-1],GT[t]) - LPIPS(SR[t-1],SR[t]))",
            "network": "AlexNet",
            "lpips_version": "0.1",
            "input": "RGB 1280x720 normalized to [-1,1]",
            "official_display_scale": "tLPIPS x 100 (tLP100)",
            "direction": "lower is better",
        },
        "per_sequence": per_sequence_rows,
        "overall_396pairs": overall_rows,
    }
    with (output_dir / "tlpips_summary.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    print("\nOverall tLPIPS results (396 pairs per method)", flush=True)
    print("=" * 70, flush=True)
    for row in overall_rows:
        print(
            f"{row['method']:25s} | tLPIPS {row['tlpips_mean']:.6f} | "
            f"tLP100 {row['tlpips_x100_mean']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
