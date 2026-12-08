"""Evaluate pretrained EDSR-L on all 400 REDS4 frames and 396 frame pairs."""
import os as _release_os

from pathlib import Path
import csv
import json

import lpips
import numpy as np
import torch
from PIL import Image
from basicsr.metrics import calculate_psnr, calculate_ssim


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
DATA_ROOT = Path((Path(_release_os.environ["VSR_DATA_ROOT"])))
SEQUENCES = ("000", "011", "015", "020")
OUTPUT_DIR = PROJECT / "metrics" / "edsr_l_results_REDS4"
BATCH_SIZE = 2


def folder(sequence):
    return PROJECT / "third_party" / "BasicSR" / "results" / f"course_EDSR_Lx4_REDS{sequence}" / "visualization" / f"REDS{sequence}"


def files(path):
    result = sorted(path.glob("*.png"))
    if len(result) != 100:
        raise ValueError(f"Expected 100 PNGs in {path}, found {len(result)}")
    return result


def load(path):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (1280, 720):
            raise ValueError(f"Expected RGB 1280x720: {path}")
        return np.asarray(image, dtype=np.uint8).copy()


def tensor(arrays, device):
    value = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float()
    return (value / 127.5 - 1.0).to(device)


def consecutive(model, paths, device):
    values = []
    for start in range(1, 100, BATCH_SIZE):
        indices = list(range(start, min(start + BATCH_SIZE, 100)))
        with torch.inference_mode():
            result = model(
                tensor([load(paths[i - 1]) for i in indices], device),
                tensor([load(paths[i]) for i in indices], device),
            ).reshape(-1).detach().cpu().numpy()
        values.extend(float(x) for x in result)
    return np.asarray(values, dtype=np.float64)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = lpips.LPIPS(net="alex", version="0.1").to(device).eval()
    print(f"EDSR-L evaluation device: {device}", flush=True)
    per_frame, per_sequence, per_pair, temporal_sequence = [], [], [], []
    all_psnr, all_ssim, all_lpips, all_tlpips = [], [], [], []

    for sequence in SEQUENCES:
        gt_files, sr_files = files(DATA_ROOT / "val_sharp" / sequence), files(folder(sequence))
        sequence_psnr, sequence_ssim, sequence_lpips = [], [], []
        print(f"Spatial EDSR-L / REDS {sequence}", flush=True)
        for start in range(0, 100, BATCH_SIZE):
            gt_arrays = [load(p) for p in gt_files[start:start+BATCH_SIZE]]
            sr_arrays = [load(p) for p in sr_files[start:start+BATCH_SIZE]]
            with torch.inference_mode():
                distances = model(tensor(sr_arrays, device), tensor(gt_arrays, device)).reshape(-1).detach().cpu().numpy()
            for offset, (gt, sr, distance) in enumerate(zip(gt_arrays, sr_arrays, distances)):
                index = start + offset
                p = float(calculate_psnr(sr, gt, 0, "HWC", False))
                s = float(calculate_ssim(sr, gt, 0, "HWC", False))
                l = float(distance)
                sequence_psnr.append(p); sequence_ssim.append(s); sequence_lpips.append(l)
                per_frame.append({"method":"EDSR-L", "sequence":sequence, "frame_index":index, "psnr":p, "ssim":s, "lpips":l})
        all_psnr.extend(sequence_psnr); all_ssim.extend(sequence_ssim); all_lpips.extend(sequence_lpips)
        per_sequence.append({
            "method":"EDSR-L", "sequence":sequence, "frame_count":100,
            "psnr_mean":float(np.mean(sequence_psnr)), "psnr_std":float(np.std(sequence_psnr)),
            "ssim_mean":float(np.mean(sequence_ssim)), "ssim_std":float(np.std(sequence_ssim)),
            "lpips_mean":float(np.mean(sequence_lpips)), "lpips_std":float(np.std(sequence_lpips)),
        })

        print(f"tLPIPS EDSR-L / REDS {sequence}", flush=True)
        gt_distances, sr_distances = consecutive(model, gt_files, device), consecutive(model, sr_files, device)
        values = np.abs(gt_distances - sr_distances); all_tlpips.extend(values.tolist())
        for index, (g, s, value) in enumerate(zip(gt_distances, sr_distances, values), start=1):
            per_pair.append({"method":"EDSR-L", "sequence":sequence, "previous_frame":index-1, "current_frame":index, "gt_consecutive_lpips":float(g), "sr_consecutive_lpips":float(s), "tlpips":float(value), "tlpips_x100":float(value*100)})
        temporal_sequence.append({"method":"EDSR-L", "sequence":sequence, "pair_count":99, "tlpips_mean":float(values.mean()), "tlpips_std":float(values.std()), "tlpips_x100_mean":float(values.mean()*100)})

    overall = [{
        "method":"EDSR-L", "frame_count":400,
        "psnr_mean":float(np.mean(all_psnr)), "psnr_std":float(np.std(all_psnr)),
        "ssim_mean":float(np.mean(all_ssim)), "ssim_std":float(np.std(all_ssim)),
        "lpips_mean":float(np.mean(all_lpips)), "lpips_std":float(np.std(all_lpips)),
        "pair_count":396, "tlpips_mean":float(np.mean(all_tlpips)),
        "tlpips_std":float(np.std(all_tlpips)), "tlpips_x100_mean":float(np.mean(all_tlpips)*100),
    }]
    write_csv(OUTPUT_DIR / "per_frame_metrics.csv", per_frame)
    write_csv(OUTPUT_DIR / "per_sequence_summary.csv", per_sequence)
    write_csv(OUTPUT_DIR / "per_pair_tlpips.csv", per_pair)
    write_csv(OUTPUT_DIR / "per_sequence_tlpips_summary.csv", temporal_sequence)
    write_csv(OUTPUT_DIR / "overall_summary.csv", overall)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps({"protocol":{"frames":400,"pairs":396,"rgb":True,"crop_border":0,"lpips":"AlexNet v0.1"},"results":overall}, indent=2), encoding="utf-8")
    row=overall[0]
    print(f"EDSR-L | PSNR {row['psnr_mean']:.4f} | SSIM {row['ssim_mean']:.6f} | LPIPS {row['lpips_mean']:.6f} | tLPIPS {row['tlpips_mean']:.6f}", flush=True)


if __name__ == "__main__":
    main()
