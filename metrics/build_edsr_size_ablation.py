"""Merge the standardized EDSR-M/EDSR-L model-size comparison."""
import os as _release_os

from pathlib import Path
import csv
import json


ROOT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'metrics'))
OUTPUT = ROOT / "edsr_size_ablation"


def csv_row(path, method):
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["method"] == method:
                return row
    raise KeyError(f"{method} not found in {path}")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    m_spatial = csv_row(ROOT / "results_REDS4" / "overall_400frames_summary.csv", "EDSR")
    m_fid = csv_row(ROOT / "fid_results_REDS4" / "fid_summary.csv", "EDSR")
    m_temporal = csv_row(ROOT / "tlpips_results_REDS4" / "overall_396pairs_tlpips_summary.csv", "EDSR")
    m_speed = load_json(ROOT / "speed_results" / "EDSR_M_REDS000_end_to_end_speed_retest.json")

    l_spatial = csv_row(ROOT / "edsr_l_results_REDS4" / "overall_summary.csv", "EDSR-L")
    l_fid = csv_row(ROOT / "edsr_l_results_REDS4" / "fid_summary.csv", "EDSR-L")
    l_speed = load_json(ROOT / "speed_results" / "EDSR_L_REDS000_end_to_end_speed.json")

    rows = [
        {
            "model": "EDSR-M",
            "initialization": "Official pretrained DIV2K",
            "num_feat": 64,
            "num_block": 16,
            "parameter_count": m_speed["parameter_count"],
            "psnr_mean": m_spatial["psnr_mean"],
            "ssim_mean": m_spatial["ssim_mean"],
            "lpips_mean": m_spatial["lpips_mean"],
            "fid": m_fid["fid"],
            "tlpips_mean": m_temporal["tlpips_mean"],
            "tlpips_x100_mean": m_temporal["tlpips_x100_mean"],
            "end_to_end_seconds_100frames": m_speed["end_to_end_seconds"],
            "milliseconds_per_frame": m_speed["average_milliseconds_per_frame"],
            "fps": m_speed["fps"],
            "peak_gpu_allocated_mib": m_speed["peak_gpu_memory_allocated_mib"],
            "peak_gpu_reserved_mib": m_speed["peak_gpu_memory_reserved_mib"],
            "gpu": m_speed["hardware"]["gpu_name"],
        },
        {
            "model": "EDSR-L",
            "initialization": "Official pretrained DIV2K",
            "num_feat": 256,
            "num_block": 32,
            "parameter_count": l_speed["parameter_count"],
            "psnr_mean": l_spatial["psnr_mean"],
            "ssim_mean": l_spatial["ssim_mean"],
            "lpips_mean": l_spatial["lpips_mean"],
            "fid": l_fid["fid"],
            "tlpips_mean": l_spatial["tlpips_mean"],
            "tlpips_x100_mean": l_spatial["tlpips_x100_mean"],
            "end_to_end_seconds_100frames": l_speed["end_to_end_seconds"],
            "milliseconds_per_frame": l_speed["average_milliseconds_per_frame"],
            "fps": l_speed["fps"],
            "peak_gpu_allocated_mib": l_speed["peak_gpu_memory_allocated_mib"],
            "peak_gpu_reserved_mib": l_speed["peak_gpu_memory_reserved_mib"],
            "gpu": l_speed["hardware"]["gpu_name"],
        },
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "EDSR_pretrained_model_size_comparison.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    payload = {
        "title": "Pretrained EDSR model-size comparison",
        "quality_protocol": "REDS4 000/011/015/020, 400 RGB frames, crop_border=0",
        "temporal_protocol": "396 adjacent-frame pairs, LPIPS-AlexNet v0.1",
        "speed_protocol": "REDS000, read 100 LR PNG + inference/postprocess + write 100 HR PNG",
        "results": rows,
    }
    (OUTPUT / "EDSR_pretrained_model_size_comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for row in rows:
        print(
            f"{row['model']}: PSNR {float(row['psnr_mean']):.4f}, "
            f"SSIM {float(row['ssim_mean']):.6f}, LPIPS {float(row['lpips_mean']):.6f}, "
            f"FID {float(row['fid']):.6f}, tLPIPS {float(row['tlpips_mean']):.6f}, "
            f"FPS {float(row['fps']):.4f}, peak {float(row['peak_gpu_allocated_mib']):.2f} MiB"
        )


if __name__ == "__main__":
    main()
