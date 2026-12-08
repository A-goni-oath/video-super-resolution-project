"""Build a unified REDS000 speed/quality table for all Part 1 methods."""
import os as _release_os

from pathlib import Path
import csv
import json
import subprocess


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
PART1_DIR = PROJECT / "results" / "part1"
SPEED_DIR = PROJECT / "metrics" / "speed_results"
QUALITY_CSV = PROJECT / "metrics" / "results_REDS000" / "summary.csv"
EDSR_JSON = SPEED_DIR / "EDSR_REDS000_end_to_end_speed.json"
OUTPUT_CSV = SPEED_DIR / "Part1_REDS000_standardized_speed_quality.csv"
OUTPUT_JSON = SPEED_DIR / "Part1_REDS000_standardized_speed_quality.json"


def cpu_name():
    try:
        completed = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "CPU"


def main():
    part1_files = sorted(PART1_DIR.glob("part1_baselines_REDS_000_*.json"))
    if not part1_files:
        raise FileNotFoundError("No REDS000 Part 1 timing JSON found")
    with part1_files[-1].open(encoding="utf-8") as file:
        traditional = json.load(file)
    with EDSR_JSON.open(encoding="utf-8") as file:
        edsr = json.load(file)
    with QUALITY_CSV.open(newline="", encoding="utf-8-sig") as file:
        quality = {row["method"]: row for row in csv.DictReader(file)}

    common = {
        "sequence": "REDS_000",
        "input_resolution": "320x180",
        "output_resolution": "1280x720",
        "scale": 4,
        "timing_definition": "read frames + process/inference + save PNG",
        "png_compression": 3,
    }
    rows = []
    cpu = cpu_name()
    for item in traditional["results"]:
        elapsed = float(item["elapsed_seconds"])
        count = int(item["frame_count"])
        q = quality[item["method"]]
        rows.append(
            {
                "method": item["method"],
                **common,
                "frame_count": count,
                "total_seconds": elapsed,
                "average_seconds_per_frame": elapsed / count,
                "average_milliseconds_per_frame": elapsed / count * 1000.0,
                "fps": float(item["fps"]),
                "processing_device": "CPU",
                "hardware": cpu,
                "psnr": float(q["psnr_mean"]),
                "ssim": float(q["ssim_mean"]),
                "lpips": float(q["lpips_mean"]),
                "read_seconds": None,
                "inference_postprocess_seconds": None,
                "png_write_seconds": None,
            }
        )

    q = quality["EDSR"]
    rows.append(
        {
            "method": "EDSR",
            **common,
            "frame_count": int(edsr["frame_count"]),
            "total_seconds": float(edsr["end_to_end_seconds"]),
            "average_seconds_per_frame": float(edsr["average_seconds_per_frame"]),
            "average_milliseconds_per_frame": float(
                edsr["average_milliseconds_per_frame"]
            ),
            "fps": float(edsr["fps"]),
            "processing_device": edsr["hardware"]["device"],
            "hardware": edsr["hardware"]["gpu_name"],
            "psnr": float(q["psnr_mean"]),
            "ssim": float(q["ssim_mean"]),
            "lpips": float(q["lpips_mean"]),
            "read_seconds": float(edsr["component_seconds"]["read"]),
            "inference_postprocess_seconds": float(
                edsr["component_seconds"]["inference_and_postprocess"]
            ),
            "png_write_seconds": float(edsr["component_seconds"]["png_write"]),
        }
    )

    fields = list(rows[0].keys())
    SPEED_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "protocol": common,
                "notes": [
                    "Model/checkpoint loading is excluded from EDSR end-to-end time.",
                    "Five EDSR warm-up iterations are excluded.",
                    "CUDA is synchronized for inference timing.",
                ],
                "results": rows,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )
    print(f"CSV:  {OUTPUT_CSV}")
    print(f"JSON: {OUTPUT_JSON}")
    for row in rows:
        print(
            f"{row['method']:25s} | {row['total_seconds']:8.4f} s | "
            f"{row['average_milliseconds_per_frame']:8.3f} ms/frame | "
            f"{row['fps']:7.4f} FPS | PSNR {row['psnr']:.4f}"
        )


if __name__ == "__main__":
    main()
