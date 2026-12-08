"""Risk-aware EDVR/TecoGAN fusion for the REDS adaptive-hybrid experiment."""

from __future__ import annotations
import os as _release_os

import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np


FRAME_ID_PATTERN = re.compile(r"(\d{8})")
DEFAULT_EDVR = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'third_party/BasicSR/results/course_EDVR_REDS1_x4/visualization/REDS4/000')
)
DEFAULT_TECOGAN = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/tecogan/REDS_000')
)
DEFAULT_GT = Path((Path(_release_os.environ["VSR_DATA_ROOT"]) / 'val_sharp/000'))
DEFAULT_OUTPUT = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/adaptive_hybrid/REDS_000')
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fuse EDVR and TecoGAN using a per-pixel artifact-risk map."
    )
    parser.add_argument("--edvr-dir", type=Path, default=DEFAULT_EDVR)
    parser.add_argument("--tecogan-dir", type=Path, default=DEFAULT_TECOGAN)
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--difference-weight", type=float, default=0.7)
    parser.add_argument("--edge-weight", type=float, default=0.3)
    parser.add_argument("--alpha-max", type=float, default=0.35)
    parser.add_argument("--normalization-percentile", type=float, default=99.0)
    parser.add_argument(
        "--temporal-history-weight",
        type=float,
        default=0.7,
        help="Previous smoothed-alpha weight; current-alpha weight is 1 minus this.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def collect_frames(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Input directory not found: {folder}")
    frames: dict[str, Path] = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        match = FRAME_ID_PATTERN.search(path.name)
        if match is None:
            continue
        frame_id = match.group(1)
        if frame_id in frames:
            raise ValueError(f"Duplicate frame ID {frame_id} in {folder}")
        frames[frame_id] = path
    if not frames:
        raise ValueError(f"No image frames found in: {folder}")
    return frames


def read_float_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return image.astype(np.float32) / 255.0


def robust_normalize(array: np.ndarray, percentile: float) -> tuple[np.ndarray, float]:
    scale = max(float(np.percentile(array, percentile)), 1e-6)
    return np.clip(array / scale, 0.0, 1.0), scale


def calculate_maps(
    edvr: np.ndarray,
    tecogan: np.ndarray,
    difference_weight: float,
    edge_weight: float,
    alpha_max: float,
    percentile: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    difference_raw = np.mean(np.abs(edvr - tecogan), axis=2)
    difference, difference_scale = robust_normalize(difference_raw, percentile)

    gray = cv2.cvtColor(edvr, cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_raw = cv2.magnitude(sobel_x, sobel_y)
    edge, edge_scale = robust_normalize(edge_raw, percentile)

    weight_sum = difference_weight + edge_weight
    if weight_sum <= 0:
        raise ValueError("difference-weight + edge-weight must be positive")
    risk = np.clip(
        (difference_weight * difference + edge_weight * edge) / weight_sum,
        0.0,
        1.0,
    )
    alpha = np.clip(alpha_max * (1.0 - risk), 0.0, alpha_max)
    hybrid = (1.0 - alpha[..., None]) * edvr + alpha[..., None] * tecogan

    stats = {
        "difference_raw_mean": float(difference_raw.mean()),
        "difference_scale": difference_scale,
        "edge_raw_mean": float(edge_raw.mean()),
        "edge_scale": edge_scale,
        "risk_mean": float(risk.mean()),
        "risk_p95": float(np.percentile(risk, 95.0)),
        "alpha_mean": float(alpha.mean()),
        "alpha_min": float(alpha.min()),
        "alpha_max_observed": float(alpha.max()),
    }
    return hybrid, risk, alpha, stats


def save_png(path: Path, image: np.ndarray) -> None:
    output = np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)
    if not cv2.imwrite(str(path), output):
        raise RuntimeError(f"Failed to write image: {path}")


def warp_previous_alpha(
    previous_alpha: np.ndarray,
    previous_gray: np.ndarray,
    current_gray: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp the previous alpha map into the current frame with backward flow.

    Farneback is evaluated from the current frame to the previous frame. Thus,
    each current pixel receives a coordinate in the previous alpha map, which
    can be sampled directly with ``cv2.remap``.
    """
    backward_flow = cv2.calcOpticalFlowFarneback(
        current_gray,
        previous_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    height, width = previous_alpha.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    map_x = grid_x + backward_flow[..., 0]
    map_y = grid_y + backward_flow[..., 1]
    warped_alpha = cv2.remap(
        previous_alpha,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    flow_magnitude = cv2.magnitude(
        backward_flow[..., 0], backward_flow[..., 1]
    )
    return warped_alpha, flow_magnitude


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.alpha_max <= 1.0:
        raise ValueError("alpha-max must be in [0, 1]")
    if not 0.0 < args.normalization_percentile <= 100.0:
        raise ValueError("normalization-percentile must be in (0, 100]")
    if not 0.0 <= args.temporal_history_weight <= 1.0:
        raise ValueError("temporal-history-weight must be in [0, 1]")

    edvr_frames = collect_frames(args.edvr_dir)
    tecogan_frames = collect_frames(args.tecogan_dir)
    gt_frames = collect_frames(args.gt_dir)
    frame_ids = sorted(edvr_frames)
    if set(frame_ids) != set(tecogan_frames) or set(frame_ids) != set(gt_frames):
        raise ValueError(
            "EDVR, TecoGAN, and GT frame IDs do not match exactly: "
            f"EDVR={len(edvr_frames)}, TecoGAN={len(tecogan_frames)}, "
            f"GT={len(gt_frames)}"
        )

    hybrid_dir = args.output_dir / "AdaptiveHybrid"
    fixed_020_dir = args.output_dir / "FixedBlend_020"
    fixed_035_dir = args.output_dir / "FixedBlend_035"
    risk_dir = args.output_dir / "RiskMap"
    alpha_dir = args.output_dir / "AlphaMap"
    simple_hybrid_dir = args.output_dir / "AdaptiveHybrid_SimpleTemporal"
    flow_hybrid_dir = args.output_dir / "AdaptiveHybrid_FlowTemporal"
    temporal_hybrid_dir = args.output_dir / "AdaptiveHybrid_Temporal"
    simple_alpha_dir = args.output_dir / "AlphaMap_SimpleTemporal"
    flow_alpha_dir = args.output_dir / "AlphaMap_FlowTemporal"
    flow_magnitude_dir = args.output_dir / "FlowMagnitude"
    output_dirs = (
        hybrid_dir,
        fixed_020_dir,
        fixed_035_dir,
        risk_dir,
        alpha_dir,
        simple_hybrid_dir,
        flow_hybrid_dir,
        temporal_hybrid_dir,
        simple_alpha_dir,
        flow_alpha_dir,
        flow_magnitude_dir,
    )
    for folder in output_dirs:
        folder.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    previous_simple_alpha: np.ndarray | None = None
    previous_flow_alpha: np.ndarray | None = None
    previous_gray: np.ndarray | None = None
    history_weight = args.temporal_history_weight
    current_weight = 1.0 - history_weight
    for index, frame_id in enumerate(frame_ids, start=1):
        hybrid_path = hybrid_dir / f"{frame_id}.png"
        fixed_020_path = fixed_020_dir / f"{frame_id}.png"
        fixed_035_path = fixed_035_dir / f"{frame_id}.png"
        risk_path = risk_dir / f"{frame_id}.png"
        alpha_path = alpha_dir / f"{frame_id}.png"
        simple_hybrid_path = simple_hybrid_dir / f"{frame_id}.png"
        flow_hybrid_path = flow_hybrid_dir / f"{frame_id}.png"
        temporal_hybrid_path = temporal_hybrid_dir / f"{frame_id}.png"
        simple_alpha_path = simple_alpha_dir / f"{frame_id}.png"
        flow_alpha_path = flow_alpha_dir / f"{frame_id}.png"
        flow_magnitude_path = flow_magnitude_dir / f"{frame_id}.png"
        frame_output_paths = (
            hybrid_path,
            fixed_020_path,
            fixed_035_path,
            risk_path,
            alpha_path,
            simple_hybrid_path,
            flow_hybrid_path,
            temporal_hybrid_path,
            simple_alpha_path,
            flow_alpha_path,
            flow_magnitude_path,
        )
        if not args.overwrite and any(
            path.exists() for path in frame_output_paths
        ):
            raise FileExistsError(
                f"Output already exists for frame {frame_id}; use --overwrite"
            )

        edvr = read_float_bgr(edvr_frames[frame_id])
        tecogan = read_float_bgr(tecogan_frames[frame_id])
        gt = read_float_bgr(gt_frames[frame_id])
        if edvr.shape != tecogan.shape or edvr.shape != gt.shape:
            raise ValueError(
                f"Shape mismatch at {frame_id}: EDVR={edvr.shape}, "
                f"TecoGAN={tecogan.shape}, GT={gt.shape}"
            )

        hybrid, risk, alpha, stats = calculate_maps(
            edvr,
            tecogan,
            args.difference_weight,
            args.edge_weight,
            args.alpha_max,
            args.normalization_percentile,
        )
        save_png(hybrid_path, hybrid)
        fixed_020 = 0.80 * edvr + 0.20 * tecogan
        fixed_035 = 0.65 * edvr + 0.35 * tecogan
        save_png(fixed_020_path, fixed_020)
        save_png(fixed_035_path, fixed_035)
        risk_uint8 = np.clip(np.rint(risk * 255.0), 0, 255).astype(np.uint8)
        risk_colour = cv2.applyColorMap(risk_uint8, cv2.COLORMAP_TURBO)
        if not cv2.imwrite(str(risk_path), risk_colour):
            raise RuntimeError(f"Failed to write risk map: {risk_path}")
        save_png(alpha_path, alpha)

        current_gray = cv2.cvtColor(edvr, cv2.COLOR_BGR2GRAY)
        current_gray_uint8 = np.clip(
            np.rint(current_gray * 255.0), 0, 255
        ).astype(np.uint8)
        if previous_simple_alpha is None:
            simple_alpha = alpha.copy()
            flow_alpha = alpha.copy()
            flow_magnitude = np.zeros_like(alpha)
        else:
            simple_alpha = np.clip(
                history_weight * previous_simple_alpha + current_weight * alpha,
                0.0,
                args.alpha_max,
            )
            warped_previous_alpha, flow_magnitude = warp_previous_alpha(
                previous_flow_alpha,
                previous_gray,
                current_gray_uint8,
            )
            flow_alpha = np.clip(
                history_weight * warped_previous_alpha + current_weight * alpha,
                0.0,
                args.alpha_max,
            )

        simple_hybrid = (
            (1.0 - simple_alpha[..., None]) * edvr
            + simple_alpha[..., None] * tecogan
        )
        flow_hybrid = (
            (1.0 - flow_alpha[..., None]) * edvr
            + flow_alpha[..., None] * tecogan
        )
        save_png(simple_hybrid_path, simple_hybrid)
        save_png(flow_hybrid_path, flow_hybrid)
        # The flow-aligned result is the canonical temporal ablation method.
        # The explicit FlowTemporal directory remains as a diagnostic alias.
        save_png(temporal_hybrid_path, flow_hybrid)
        save_png(simple_alpha_path, simple_alpha)
        save_png(flow_alpha_path, flow_alpha)
        flow_vis, _ = robust_normalize(flow_magnitude, 99.0)
        flow_vis_uint8 = np.clip(
            np.rint(flow_vis * 255.0), 0, 255
        ).astype(np.uint8)
        flow_vis_colour = cv2.applyColorMap(flow_vis_uint8, cv2.COLORMAP_TURBO)
        if not cv2.imwrite(str(flow_magnitude_path), flow_vis_colour):
            raise RuntimeError(
                f"Failed to write flow magnitude: {flow_magnitude_path}"
            )

        rows.append(
            {
                "frame_id": frame_id,
                **stats,
                "simple_alpha_mean": float(simple_alpha.mean()),
                "flow_alpha_mean": float(flow_alpha.mean()),
                "flow_magnitude_mean": float(flow_magnitude.mean()),
                "flow_magnitude_p95": float(
                    np.percentile(flow_magnitude, 95.0)
                ),
            }
        )
        previous_simple_alpha = simple_alpha
        previous_flow_alpha = flow_alpha
        previous_gray = current_gray_uint8
        if index == 1 or index % 10 == 0 or index == len(frame_ids):
            print(f"Processed {index:3d}/{len(frame_ids)} frames")

    stats_path = args.output_dir / "per_frame_fusion_stats.csv"
    with stats_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "method": "AdaptiveHybrid",
        "formula": {
            "risk": "R = 0.7 * D + 0.3 * E",
            "alpha": "alpha = 0.35 * (1 - R)",
            "hybrid": "(1 - alpha) * EDVR + alpha * TecoGAN",
        },
        "parameters": {
            "difference_weight": args.difference_weight,
            "edge_weight": args.edge_weight,
            "alpha_max": args.alpha_max,
            "normalization_percentile": args.normalization_percentile,
            "temporal_history_weight": args.temporal_history_weight,
            "temporal_current_weight": 1.0 - args.temporal_history_weight,
        },
        "frame_count": len(frame_ids),
        "frame_id_first": frame_ids[0],
        "frame_id_last": frame_ids[-1],
        "mean_risk": float(np.mean([row["risk_mean"] for row in rows])),
        "mean_alpha": float(np.mean([row["alpha_mean"] for row in rows])),
        "mean_simple_temporal_alpha": float(
            np.mean([row["simple_alpha_mean"] for row in rows])
        ),
        "mean_flow_temporal_alpha": float(
            np.mean([row["flow_alpha_mean"] for row in rows])
        ),
        "temporal_formulas": {
            "simple": "alpha_s[t] = 0.7 * alpha_s[t-1] + 0.3 * alpha[t]",
            "flow": "alpha_f[t] = 0.7 * Warp(alpha_f[t-1]) + 0.3 * alpha[t]",
            "flow_method": "OpenCV Farneback backward flow and cv2.remap",
        },
        "ablation_variants": {
            "FixedBlend_020": "0.80 * EDVR + 0.20 * TecoGAN",
            "FixedBlend_035": "0.65 * EDVR + 0.35 * TecoGAN",
            "AdaptiveHybrid": "Risk-aware per-pixel alpha without temporal smoothing",
            "AdaptiveHybrid_Temporal": "Flow-aligned alpha smoothing",
            "AdaptiveHybrid_SimpleTemporal": "Additional EMA-only ablation",
        },
        "inputs": {
            "edvr": str(args.edvr_dir),
            "tecogan": str(args.tecogan_dir),
            "gt_alignment_only": str(args.gt_dir),
        },
    }
    summary_path = args.output_dir / "fusion_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print(f"\nAdaptive hybrid frames: {hybrid_dir}")
    print(f"Fixed blend 0.20:       {fixed_020_dir}")
    print(f"Fixed blend 0.35:       {fixed_035_dir}")
    print(f"Risk maps:             {risk_dir}")
    print(f"Alpha maps:            {alpha_dir}")
    print(f"Simple temporal:       {simple_hybrid_dir}")
    print(f"Flow temporal:         {flow_hybrid_dir}")
    print(f"Canonical temporal:    {temporal_hybrid_dir}")
    print(f"Summary:               {summary_path}")


if __name__ == "__main__":
    main()
