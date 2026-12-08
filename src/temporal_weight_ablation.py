"""Generate simple and flow-aligned temporal-alpha weight ablations."""

from __future__ import annotations
import os as _release_os

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from adaptive_hybrid import (
    DEFAULT_EDVR,
    DEFAULT_TECOGAN,
    calculate_maps,
    collect_frames,
    read_float_bgr,
    save_png,
)


DEFAULT_OUTPUT = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/adaptive_hybrid/temporal_weight_ablation/REDS_000')
)
HISTORY_WEIGHTS = (0.3, 0.5, 0.7)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--edvr-dir", type=Path, default=DEFAULT_EDVR)
    parser.add_argument("--tecogan-dir", type=Path, default=DEFAULT_TECOGAN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def method_name(kind: str, history_weight: float) -> str:
    return f"{kind}_h{int(round(history_weight * 100)):03d}"


def backward_flow(previous_gray: np.ndarray, current_gray: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(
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


def warp_alpha(previous_alpha: np.ndarray, flow: np.ndarray) -> np.ndarray:
    height, width = previous_alpha.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    return cv2.remap(
        previous_alpha,
        grid_x + flow[..., 0],
        grid_y + flow[..., 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def main() -> None:
    args = parse_args()
    edvr_frames = collect_frames(args.edvr_dir)
    tecogan_frames = collect_frames(args.tecogan_dir)
    frame_ids = sorted(edvr_frames)
    if set(frame_ids) != set(tecogan_frames):
        raise ValueError("EDVR and TecoGAN frame IDs do not match")
    if len(frame_ids) != 100:
        raise ValueError(f"Expected 100 frames, found {len(frame_ids)}")

    output_dirs: dict[tuple[str, float], Path] = {}
    for kind in ("Simple", "Flow"):
        for weight in HISTORY_WEIGHTS:
            folder = args.output_dir / method_name(kind, weight)
            folder.mkdir(parents=True, exist_ok=True)
            output_dirs[(kind, weight)] = folder

    previous_simple: dict[float, np.ndarray] = {}
    previous_flow: dict[float, np.ndarray] = {}
    previous_gray: np.ndarray | None = None
    stats_rows: list[dict[str, object]] = []

    for index, frame_id in enumerate(frame_ids, start=1):
        edvr = read_float_bgr(edvr_frames[frame_id])
        tecogan = read_float_bgr(tecogan_frames[frame_id])
        if edvr.shape != tecogan.shape:
            raise ValueError(f"Shape mismatch at frame {frame_id}")
        _, _, raw_alpha, _ = calculate_maps(
            edvr,
            tecogan,
            difference_weight=0.7,
            edge_weight=0.3,
            alpha_max=0.35,
            percentile=99.0,
        )
        current_gray = cv2.cvtColor(edvr, cv2.COLOR_BGR2GRAY)
        current_gray = np.clip(np.rint(current_gray * 255.0), 0, 255).astype(
            np.uint8
        )
        flow = None if previous_gray is None else backward_flow(
            previous_gray, current_gray
        )

        for history_weight in HISTORY_WEIGHTS:
            current_weight = 1.0 - history_weight
            if previous_gray is None:
                simple_alpha = raw_alpha.copy()
                flow_alpha = raw_alpha.copy()
            else:
                simple_alpha = np.clip(
                    history_weight * previous_simple[history_weight]
                    + current_weight * raw_alpha,
                    0.0,
                    0.35,
                )
                warped = warp_alpha(previous_flow[history_weight], flow)
                flow_alpha = np.clip(
                    history_weight * warped + current_weight * raw_alpha,
                    0.0,
                    0.35,
                )

            for kind, alpha in (("Simple", simple_alpha), ("Flow", flow_alpha)):
                output_path = output_dirs[(kind, history_weight)] / f"{frame_id}.png"
                if output_path.exists() and not args.overwrite:
                    raise FileExistsError(
                        f"Output exists: {output_path}; use --overwrite"
                    )
                hybrid = (1.0 - alpha[..., None]) * edvr + alpha[..., None] * tecogan
                save_png(output_path, hybrid)
                stats_rows.append(
                    {
                        "method": method_name(kind, history_weight),
                        "frame_id": frame_id,
                        "history_weight": history_weight,
                        "current_weight": current_weight,
                        "alpha_mean": float(alpha.mean()),
                        "alpha_std": float(alpha.std()),
                    }
                )

            previous_simple[history_weight] = simple_alpha
            previous_flow[history_weight] = flow_alpha

        previous_gray = current_gray
        if index == 1 or index % 10 == 0 or index == len(frame_ids):
            print(f"Processed {index:3d}/{len(frame_ids)} frames", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_frame_alpha_stats.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(stats_rows[0]))
        writer.writeheader()
        writer.writerows(stats_rows)

    manifest = {
        "sequence": "REDS 000",
        "frame_count": len(frame_ids),
        "history_weights": list(HISTORY_WEIGHTS),
        "current_weights": [1.0 - value for value in HISTORY_WEIGHTS],
        "variants": [
            method_name(kind, weight)
            for kind in ("Simple", "Flow")
            for weight in HISTORY_WEIGHTS
        ],
        "flow": "Farneback current-to-previous backward flow and cv2.remap",
    }
    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
    print(f"Results: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
