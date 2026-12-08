import os as _release_os
from pathlib import Path
import csv
import json

import cv2
import numpy as np
from PIL import Image


GT_DIR = Path(
    (Path(_release_os.environ["VSR_DATA_ROOT"]) / 'val_sharp/000')
)

METHOD_DIRS = {
    "Bicubic": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/part1/bicubic/REDS_000')
    ),
    "Lanczos": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/part1/lanczos/REDS_000')
    ),
    "TemporalAverage": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/part1/temporal_average/REDS_000')
    ),
    "TemporalAverage_Unsharp": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/part1/temporal_average_unsharp/REDS_000')
    ),
    "EDSR": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'third_party/BasicSR/results/course_EDSR_Mx4_REDS000/visualization/REDS000')
    ),
    "EDVR": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'third_party/BasicSR/results/course_EDVR_REDS1_x4/visualization/REDS4/000')
    ),
    "TecoGAN": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/tecogan/REDS_000')
    ),
}

OUTPUT_DIR = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'metrics/temporal_results_REDS000')
)


def list_pngs(folder):
    files = sorted(folder.glob("*.png"))

    if len(files) != 100:
        raise ValueError(
            f"{folder}: expected 100 PNG files, "
            f"found {len(files)}"
        )

    return files


def load_rgb(path):
    return np.asarray(
        Image.open(path).convert("RGB"),
        dtype=np.float32,
    )


def to_gray_uint8(rgb):
    return cv2.cvtColor(
        np.clip(rgb, 0, 255).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    )


def estimate_flow(previous_rgb, current_rgb):
    """
    返回：
    forward: previous -> current
    backward: current -> previous
    """
    previous_gray = to_gray_uint8(previous_rgb)
    current_gray = to_gray_uint8(current_rgb)

    forward_estimator = cv2.DISOpticalFlow_create(
        cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
    )
    backward_estimator = cv2.DISOpticalFlow_create(
        cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
    )

    forward = forward_estimator.calc(
        previous_gray,
        current_gray,
        None,
    )

    backward = backward_estimator.calc(
        current_gray,
        previous_gray,
        None,
    )

    return forward, backward


def build_remap(flow):
    height, width = flow.shape[:2]

    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )

    map_x = grid_x + flow[..., 0]
    map_y = grid_y + flow[..., 1]

    return map_x, map_y


def warp_to_current(previous_image, backward_flow):
    map_x, map_y = build_remap(backward_flow)

    warped = cv2.remap(
        previous_image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    return warped


def create_valid_mask(forward_flow, backward_flow):
    """
    使用图像边界和前后向光流一致性排除：
    1. 越界像素
    2. 遮挡区域
    3. 明显不可靠的光流
    """
    height, width = backward_flow.shape[:2]
    map_x, map_y = build_remap(backward_flow)

    inside = (
        (map_x >= 0)
        & (map_x <= width - 1)
        & (map_y >= 0)
        & (map_y <= height - 1)
    )

    forward_at_previous = cv2.remap(
        forward_flow,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    consistency_error = np.linalg.norm(
        backward_flow + forward_at_previous,
        axis=2,
    )

    # 小于1.5像素认为前后向光流基本一致
    consistent = consistency_error < 1.5

    return inside & consistent


def masked_mean(error_map, valid_mask):
    valid_values = error_map[valid_mask]

    if valid_values.size == 0:
        raise RuntimeError("No valid pixels for temporal metric")

    return float(np.mean(valid_values))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    gt_files = list_pngs(GT_DIR)

    method_files = {
        method: list_pngs(folder)
        for method, folder in METHOD_DIRS.items()
    }

    previous_gt = load_rgb(gt_files[0])

    previous_sr = {
        method: load_rgb(files[0])
        for method, files in method_files.items()
    }

    per_pair_rows = []
    method_values = {
        method: {
            "warp_mae": [],
            "gt_twe": [],
            "valid_fraction": [],
        }
        for method in METHOD_DIRS
    }

    # 100帧产生99组相邻帧对
    for frame_index in range(1, len(gt_files)):
        current_gt = load_rgb(gt_files[frame_index])

        forward_flow, backward_flow = estimate_flow(
            previous_gt,
            current_gt,
        )

        valid_mask = create_valid_mask(
            forward_flow,
            backward_flow,
        )

        warped_previous_gt = warp_to_current(
            previous_gt,
            backward_flow,
        )

        gt_temporal_change = (
            current_gt - warped_previous_gt
        )

        valid_fraction = float(np.mean(valid_mask))

        for method, files in method_files.items():
            current_sr = load_rgb(files[frame_index])

            if current_sr.shape != current_gt.shape:
                raise ValueError(
                    f"{method}, frame {frame_index}: "
                    f"SR shape {current_sr.shape} does not "
                    f"match GT shape {current_gt.shape}"
                )

            warped_previous_sr = warp_to_current(
                previous_sr[method],
                backward_flow,
            )

            sr_temporal_change = (
                current_sr - warped_previous_sr
            )

            # 普通光流变形误差，仅作为辅助指标
            warp_error_map = np.mean(
                np.abs(
                    current_sr - warped_previous_sr
                ),
                axis=2,
            )

            # 主要指标：SR帧间变化与GT帧间变化的差异
            gt_twe_map = np.mean(
                np.abs(
                    sr_temporal_change
                    - gt_temporal_change
                ),
                axis=2,
            )

            warp_mae = masked_mean(
                warp_error_map,
                valid_mask,
            )

            gt_twe = masked_mean(
                gt_twe_map,
                valid_mask,
            )

            method_values[method]["warp_mae"].append(
                warp_mae
            )
            method_values[method]["gt_twe"].append(
                gt_twe
            )
            method_values[method]["valid_fraction"].append(
                valid_fraction
            )

            per_pair_rows.append(
                {
                    "method": method,
                    "previous_frame": frame_index - 1,
                    "current_frame": frame_index,
                    "warp_mae": warp_mae,
                    "gt_twe": gt_twe,
                    "valid_fraction": valid_fraction,
                }
            )

            previous_sr[method] = current_sr

        previous_gt = current_gt

        if frame_index % 10 == 0:
            print(
                f"Processed {frame_index}/99 frame pairs"
            )

    summary = {}

    for method, values in method_values.items():
        summary[method] = {
            "pair_count": len(values["gt_twe"]),
            "warp_mae_mean": float(
                np.mean(values["warp_mae"])
            ),
            "warp_mae_std": float(
                np.std(values["warp_mae"])
            ),
            "gt_twe_mean": float(
                np.mean(values["gt_twe"])
            ),
            "gt_twe_std": float(
                np.std(values["gt_twe"])
            ),
            "valid_fraction_mean": float(
                np.mean(values["valid_fraction"])
            ),
        }

    per_pair_path = OUTPUT_DIR / "per_pair_temporal.csv"

    with per_pair_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "method",
                "previous_frame",
                "current_frame",
                "warp_mae",
                "gt_twe",
                "valid_fraction",
            ],
        )
        writer.writeheader()
        writer.writerows(per_pair_rows)

    summary_csv_path = OUTPUT_DIR / "temporal_summary.csv"

    with summary_csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "method",
                "pair_count",
                "warp_mae_mean",
                "warp_mae_std",
                "gt_twe_mean",
                "gt_twe_std",
                "valid_fraction_mean",
            ]
        )

        for method, values in summary.items():
            writer.writerow(
                [
                    method,
                    values["pair_count"],
                    values["warp_mae_mean"],
                    values["warp_mae_std"],
                    values["gt_twe_mean"],
                    values["gt_twe_std"],
                    values["valid_fraction_mean"],
                ]
            )

    summary_json_path = OUTPUT_DIR / "temporal_summary.json"

    with summary_json_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\nTemporal consistency results")
    print("=" * 75)

    for method, values in summary.items():
        print(
            f"{method:26s} | "
            f"GT-TWE {values['gt_twe_mean']:.4f} | "
            f"Warp MAE {values['warp_mae_mean']:.4f}"
        )

    print(f"\nPer-pair CSV: {per_pair_path}")
    print(f"Summary CSV:  {summary_csv_path}")
    print(f"Summary JSON: {summary_json_path}")


if __name__ == "__main__":
    main()