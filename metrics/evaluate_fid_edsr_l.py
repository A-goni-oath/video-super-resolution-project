"""Compute FID for pretrained EDSR-L against the 400 REDS4 GT frames."""
import os as _release_os

from pathlib import Path
import csv
import json
import torch
import torch_fidelity

from evaluate_fid_reds4 import ImagePathDataset, collect_gt_paths

PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
OUTPUT_DIR = PROJECT / "metrics" / "edsr_l_results_REDS4"
CACHE_DIR = PROJECT / "metrics" / "fid_cache"
SEQUENCES = ("000", "011", "015", "020")


def collect_paths():
    result = []
    for sequence in SEQUENCES:
        folder = PROJECT / "third_party" / "BasicSR" / "results" / f"course_EDSR_Lx4_REDS{sequence}" / "visualization" / f"REDS{sequence}"
        paths = sorted(folder.glob("*.png"))
        if len(paths) != 100:
            raise ValueError(f"Expected 100 PNGs in {folder}, found {len(paths)}")
        result.extend(paths)
    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True); CACHE_DIR.mkdir(parents=True, exist_ok=True)
    metrics = torch_fidelity.calculate_metrics(
        input1=ImagePathDataset(collect_paths()), input2=ImagePathDataset(collect_gt_paths()),
        cuda=torch.cuda.is_available(), batch_size=16, fid=True, isc=False, kid=False,
        ppl=False, feature_extractor="inception-v3-compat", feature_layer_fid="2048",
        cache=True, cache_root=str(CACHE_DIR), input1_cache_name="REDS4_400_EDSR-L_20261120",
        input2_cache_name="REDS4_400_GT_20261120", verbose=True,
    )
    fid = float(metrics[torch_fidelity.KEY_METRIC_FID])
    row = {"method":"EDSR-L", "image_count":400, "fid":fid}
    with (OUTPUT_DIR / "fid_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f, fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
    (OUTPUT_DIR / "fid_summary.json").write_text(json.dumps({"protocol":{"images":400,"reference":"REDS4 GT","implementation":"torch-fidelity 0.3.0","direction":"lower is better"},"results":[row]}, indent=2), encoding="utf-8")
    print(f"EDSR-L FID: {fid:.6f}", flush=True)


if __name__ == "__main__":
    main()
