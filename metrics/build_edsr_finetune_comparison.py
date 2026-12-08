"""Build the official-pretrained versus REDS-finetuned EDSR-M comparison."""
import os as _release_os

from pathlib import Path
import csv
import json


ROOT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'metrics'))
OUT = ROOT / "edsr_finetune_comparison"


def csv_by_method(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return {row["method"]: row for row in csv.DictReader(file)}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    spatial = csv_by_method(ROOT / "results_REDS4" / "overall_400frames_summary.csv")
    temporal = csv_by_method(ROOT / "tlpips_results_REDS4" / "overall_396pairs_tlpips_summary.csv")
    fid = csv_by_method(ROOT / "fid_results_REDS4" / "fid_summary.csv")
    official_speed = load_json(ROOT / "speed_results" / "EDSR_M_official_paired_with_FT10k_speed.json")
    finetuned_speed = load_json(ROOT / "speed_results" / "EDSR_FT10k_REDS000_end_to_end_speed.json")

    specs = (
        ("EDSR", "Official pretrained DIV2K", 0, official_speed),
        ("EDSR-Finetuned-10k", "Official pretrained + REDS 000-018 fine-tuning", 10000, finetuned_speed),
    )
    rows = []
    for method, initialization, iterations, speed in specs:
        rows.append({
            "method": method,
            "initialization": initialization,
            "selected_iterations": iterations,
            "selection_rule": "highest PSNR on held-out train_sample sequence 019" if iterations else "not applicable",
            "parameter_count": speed["parameter_count"],
            "psnr_mean": spatial[method]["psnr_mean"],
            "ssim_mean": spatial[method]["ssim_mean"],
            "lpips_mean": spatial[method]["lpips_mean"],
            "fid": fid[method]["fid"],
            "tlpips_mean": temporal[method]["tlpips_mean"],
            "tlpips_x100_mean": temporal[method]["tlpips_x100_mean"],
            "end_to_end_seconds_100frames": speed["end_to_end_seconds"],
            "milliseconds_per_frame": speed["average_milliseconds_per_frame"],
            "fps": speed["fps"],
            "peak_gpu_allocated_mib": speed["peak_gpu_memory_allocated_mib"],
            "peak_gpu_reserved_mib": speed["peak_gpu_memory_reserved_mib"],
            "gpu": speed["hardware"]["gpu_name"],
        })

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "EDSR_M_official_vs_finetuned_10k.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    payload = {
        "quality_protocol": "REDS4 000/011/015/020, 400 RGB frames, crop_border=0, LPIPS-AlexNet v0.1",
        "temporal_protocol": "396 adjacent-frame pairs",
        "speed_protocol": "paired runs on REDS000: read LR + inference/postprocess + save PNG",
        "results": rows,
    }
    (OUT / "EDSR_M_official_vs_finetuned_10k.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for row in rows:
        print(
            f"{row['method']:22s} PSNR {float(row['psnr_mean']):.4f} "
            f"SSIM {float(row['ssim_mean']):.6f} LPIPS {float(row['lpips_mean']):.6f} "
            f"FID {float(row['fid']):.6f} tLPIPS {float(row['tlpips_mean']):.6f} "
            f"FPS {float(row['fps']):.4f}"
        )


if __name__ == "__main__":
    main()
