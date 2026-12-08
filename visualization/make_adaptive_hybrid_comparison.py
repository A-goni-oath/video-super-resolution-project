"""Create REDS4 qualitative figures for the AdaptiveHybrid extension."""

from __future__ import annotations
import os as _release_os

import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


PROJECT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"])))
DATA_ROOT = Path((Path(_release_os.environ["VSR_DATA_ROOT"])))
OUTPUT_DIR = PROJECT / "visualization" / "adaptive_hybrid_REDS4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FRAME_ID_PATTERN = re.compile(r"(\d{8})")

# Selected reproducibly from the per-frame table: strong EDVR-to-hybrid LPIPS
# improvement, elevated risk, and coverage of people, edges, and textures.
SELECTIONS = (
    {
        "sequence": "011",
        "frame": 46,
        "crop": (650, 140, 1180, 670),
        "reason": "people, vehicle edges, text, and gravel texture",
    },
    {
        "sequence": "015",
        "frame": 79,
        "crop": (300, 180, 830, 710),
        "reason": "moving pedestrians and high-contrast scene structure",
    },
    {
        "sequence": "020",
        "frame": 93,
        "crop": (650, 140, 1180, 670),
        "reason": "irregular wooden structures and foliage texture",
    },
)

METHODS = ("GT", "EDVR", "TecoGAN", "Risk Map", "AdaptiveHybrid")


def method_dir(method: str, sequence: str) -> Path:
    if method == "GT":
        return DATA_ROOT / "val_sharp" / sequence
    if method == "EDVR":
        run = "course_EDVR_REDS1_x4" if sequence == "000" else "course_EDVR_REDS3_x4"
        return (
            PROJECT
            / "third_party"
            / "BasicSR"
            / "results"
            / run
            / "visualization"
            / "REDS4"
            / sequence
        )
    if method == "TecoGAN":
        return PROJECT / "results" / "tecogan" / f"REDS_{sequence}"
    if method == "Risk Map":
        return (
            PROJECT
            / "results"
            / "adaptive_hybrid"
            / f"REDS_{sequence}"
            / "RiskMap"
        )
    if method == "AdaptiveHybrid":
        return (
            PROJECT
            / "results"
            / "adaptive_hybrid"
            / f"REDS_{sequence}"
            / "AdaptiveHybrid"
        )
    raise KeyError(method)


def indexed_frames(folder: Path) -> dict[str, Path]:
    frames: dict[str, Path] = {}
    for path in sorted(folder.glob("*.png")):
        match = FRAME_ID_PATTERN.search(path.name)
        if match:
            frames[match.group(1)] = path
    return frames


def load_image(method: str, sequence: str, frame: int) -> Image.Image:
    frame_id = f"{frame:08d}"
    frames = indexed_frames(method_dir(method, sequence))
    if frame_id not in frames:
        raise FileNotFoundError(f"{method} REDS {sequence}, frame {frame_id}")
    with Image.open(frames[frame_id]) as image:
        rgb = image.convert("RGB").copy()
    if rgb.size != (1280, 720):
        raise ValueError(f"Unexpected size {rgb.size}: {frames[frame_id]}")
    return rgb


def load_metric_lookup() -> tuple[dict[tuple[str, int], dict], dict[tuple[str, int], dict]]:
    quality: dict[tuple[str, int], dict] = {}
    quality_path = (
        PROJECT
        / "metrics"
        / "adaptive_hybrid_REDS4"
        / "quality"
        / "per_frame_metrics.csv"
    )
    with quality_path.open("r", newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            quality[(row["sequence"], int(row["frame_index"]))] = row

    risks: dict[tuple[str, int], dict] = {}
    risk_path = (
        PROJECT
        / "results"
        / "adaptive_hybrid"
        / "REDS4_per_frame_fusion_stats.csv"
    )
    with risk_path.open("r", newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            risks[(row["sequence"], int(row["frame_id"]))] = row
    return quality, risks


def make_grid(cropped: bool, output_stem: str) -> None:
    rows = len(METHODS)
    columns = len(SELECTIONS)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(15, 14 if not cropped else 15),
        squeeze=False,
    )

    for column, selection in enumerate(SELECTIONS):
        sequence = selection["sequence"]
        frame = selection["frame"]
        for row, method in enumerate(METHODS):
            image = load_image(method, sequence, frame)
            if cropped:
                image = image.crop(selection["crop"])
            axis = axes[row, column]
            axis.imshow(image)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_linewidth(0.8)
                spine.set_color("#333333")

            if row == 0:
                axis.set_title(
                    f"REDS {sequence} — Frame {frame:08d}",
                    fontsize=13,
                    pad=8,
                )
            if column == 0:
                label = method
                if method == "Risk Map":
                    label += "\nblue: low, red: high"
                axis.set_ylabel(
                    label,
                    fontsize=12,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=16,
                )

    subtitle = (
        "Full-frame comparison"
        if not cropped
        else "Matched 530×530 crops highlighting people, edges, and uncertain textures"
    )
    fig.suptitle(
        f"AdaptiveHybrid qualitative comparison — {subtitle}",
        fontsize=16,
        y=0.995,
    )
    fig.subplots_adjust(
        left=0.13,
        right=0.995,
        top=0.965,
        bottom=0.015,
        wspace=0.018,
        hspace=0.07 if not cropped else 0.035,
    )
    png_path = OUTPUT_DIR / f"{output_stem}.png"
    pdf_path = OUTPUT_DIR / f"{output_stem}.pdf"
    fig.savefig(png_path, dpi=260, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def save_selection_manifest() -> None:
    quality, risks = load_metric_lookup()
    rows = []
    for selection in SELECTIONS:
        key = (selection["sequence"], selection["frame"])
        q = quality[key]
        r = risks[key]
        rows.append(
            {
                **selection,
                "crop": list(selection["crop"]),
                "adaptive_psnr": float(q["psnr"]),
                "adaptive_ssim": float(q["ssim"]),
                "adaptive_lpips": float(q["lpips"]),
                "risk_mean": float(r["risk_mean"]),
                "risk_p95": float(r["risk_p95"]),
                "alpha_mean": float(r["alpha_mean"]),
            }
        )
    with (OUTPUT_DIR / "selected_frames.json").open("w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2, ensure_ascii=False)


def main() -> None:
    make_grid(False, "adaptive_hybrid_qualitative_full")
    make_grid(True, "adaptive_hybrid_qualitative_crops")
    save_selection_manifest()
    print(f"Selection manifest: {OUTPUT_DIR / 'selected_frames.json'}")


if __name__ == "__main__":
    main()
