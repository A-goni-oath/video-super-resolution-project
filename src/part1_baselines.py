import os as _release_os
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

METHOD_FOLDER_NAMES = {
    "bicubic": "bicubic",
    "lanczos": "lanczos",
    "temporal_average": "temporal_average",
    "temporal_average_unsharp": "temporal_average_unsharp",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Part 1 baselines for video super-resolution."
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory containing LR video frames.",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Root directory used to save all baseline outputs.",
    )

    parser.add_argument(
        "--sequence-name",
        type=str,
        default="REDS_000",
        help="Sequence folder name under each method directory.",
    )

    parser.add_argument(
        "--method",
        type=str,
        default="all",
        choices=[
            "all",
            "bicubic",
            "lanczos",
            "temporal_average",
            "temporal_average_unsharp",
        ],
        help="Baseline method to run.",
    )

    parser.add_argument(
        "--scale",
        type=int,
        default=4,
        help="Spatial upscaling factor.",
    )

    parser.add_argument(
        "--weights",
        type=str,
        default="0.1,0.2,0.4,0.2,0.1",
        help="Comma-separated temporal averaging weights.",
    )

    parser.add_argument(
        "--gaussian-sigma",
        type=float,
        default=1.0,
        help="Gaussian sigma used by Unsharp Masking.",
    )

    parser.add_argument(
        "--unsharp-amount",
        type=float,
        default=0.5,
        help="Strength of Unsharp Masking.",
    )

    parser.add_argument(
        "--png-compression",
        type=int,
        default=3,
        choices=range(0, 10),
        help="PNG compression from 0 to 9.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow existing output images to be overwritten.",
    )

    return parser.parse_args()


def list_input_frames(input_dir: Path):
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    frames = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not frames:
        raise FileNotFoundError(
            f"No supported image files were found in: {input_dir}"
        )

    stems = [path.stem for path in frames]
    if len(stems) != len(set(stems)):
        raise ValueError("Duplicate frame stems detected in input directory.")

    return frames


def read_image(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"Failed to read image: {path}")

    return image


def validate_frame_sizes(frame_paths):
    first_image = read_image(frame_paths[0])
    expected_shape = first_image.shape

    for frame_path in frame_paths[1:]:
        image = read_image(frame_path)

        if image.shape != expected_shape:
            raise ValueError(
                f"Inconsistent frame size: {frame_path}\n"
                f"Expected: {expected_shape}, found: {image.shape}"
            )

    return expected_shape


def prepare_output_directory(
    output_root: Path,
    method: str,
    sequence_name: str,
    overwrite: bool,
):
    output_dir = (
        output_root
        / METHOD_FOLDER_NAMES[method]
        / sequence_name
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    existing_pngs = list(output_dir.glob("*.png"))

    if existing_pngs and not overwrite:
        raise FileExistsError(
            f"Output directory already contains {len(existing_pngs)} PNG files:\n"
            f"{output_dir}\n"
            f"Use --overwrite if you want to replace them."
        )

    return output_dir


def save_png(image, output_path: Path, compression: int):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    success = cv2.imwrite(
        str(output_path),
        image,
        [cv2.IMWRITE_PNG_COMPRESSION, compression],
    )

    if not success:
        raise RuntimeError(f"Failed to save image: {output_path}")


def resize_image(image, scale: int, interpolation: int):
    height, width = image.shape[:2]

    output_width = width * scale
    output_height = height * scale

    return cv2.resize(
        image,
        (output_width, output_height),
        interpolation=interpolation,
    )


def reflect_index(index: int, length: int):
    """
    Reflect indices at sequence boundaries.

    For frame 0 with offsets [-2, -1, 0, 1, 2], this produces:
    [2, 1, 0, 1, 2].
    """
    if length <= 1:
        return 0

    while index < 0 or index >= length:
        if index < 0:
            index = -index

        if index >= length:
            index = 2 * length - 2 - index

    return index


def parse_temporal_weights(weight_string: str):
    try:
        weights = [
            float(value.strip())
            for value in weight_string.split(",")
        ]
    except ValueError as error:
        raise ValueError(
            f"Invalid temporal weights: {weight_string}"
        ) from error

    if len(weights) < 1:
        raise ValueError("At least one temporal weight is required.")

    if len(weights) % 2 == 0:
        raise ValueError(
            "The number of temporal weights must be odd."
        )

    if any(weight < 0 for weight in weights):
        raise ValueError("Temporal weights cannot be negative.")

    total = sum(weights)

    if total <= 0:
        raise ValueError("The sum of temporal weights must be positive.")

    # Normalize automatically to ensure the weights sum to one.
    weights = [weight / total for weight in weights]

    return np.asarray(weights, dtype=np.float32)


def run_interpolation(
    frame_paths,
    output_dir: Path,
    scale: int,
    interpolation: int,
    png_compression: int,
    method_name: str,
):
    start_time = time.perf_counter()

    for frame_index, frame_path in enumerate(frame_paths):
        image = read_image(frame_path)

        output = resize_image(
            image=image,
            scale=scale,
            interpolation=interpolation,
        )

        output_path = output_dir / f"{frame_path.stem}.png"

        save_png(
            image=output,
            output_path=output_path,
            compression=png_compression,
        )

        if (frame_index + 1) % 10 == 0:
            print(
                f"[{method_name}] "
                f"{frame_index + 1}/{len(frame_paths)} frames"
            )

    elapsed_time = time.perf_counter() - start_time
    fps = len(frame_paths) / elapsed_time

    return {
        "method": method_name,
        "frame_count": len(frame_paths),
        "elapsed_seconds": elapsed_time,
        "fps": fps,
        "output_directory": str(output_dir),
    }


def apply_unsharp_mask(
    image: np.ndarray,
    gaussian_sigma: float,
    amount: float,
):
    image_float = image.astype(np.float32)

    blurred = cv2.GaussianBlur(
        image_float,
        ksize=(0, 0),
        sigmaX=gaussian_sigma,
        sigmaY=gaussian_sigma,
    )

    sharpened = image_float + amount * (image_float - blurred)

    return np.clip(
        np.rint(sharpened),
        0,
        255,
    ).astype(np.uint8)


def run_temporal_average(
    frame_paths,
    output_dir: Path,
    scale: int,
    weights: np.ndarray,
    png_compression: int,
    use_unsharp: bool,
    gaussian_sigma: float,
    unsharp_amount: float,
    method_name: str,
):
    start_time = time.perf_counter()

    print(f"[{method_name}] Bicubic upsampling input frames...")

    # Temporal fusion is applied after Bicubic upsampling.
    bicubic_frames = []

    for frame_index, frame_path in enumerate(frame_paths):
        image = read_image(frame_path)

        upscaled = resize_image(
            image=image,
            scale=scale,
            interpolation=cv2.INTER_CUBIC,
        )

        bicubic_frames.append(upscaled)

        if (frame_index + 1) % 10 == 0:
            print(
                f"[{method_name}] Bicubic preprocessing "
                f"{frame_index + 1}/{len(frame_paths)}"
            )

    radius = len(weights) // 2
    offsets = list(range(-radius, radius + 1))

    print(
        f"[{method_name}] Temporal offsets: {offsets}, "
        f"weights: {weights.tolist()}"
    )

    for center_index, frame_path in enumerate(frame_paths):
        accumulator = np.zeros_like(
            bicubic_frames[center_index],
            dtype=np.float32,
        )

        for offset, weight in zip(offsets, weights):
            neighbor_index = reflect_index(
                center_index + offset,
                len(bicubic_frames),
            )

            accumulator += (
                bicubic_frames[neighbor_index].astype(np.float32)
                * weight
            )

        averaged = np.clip(
            np.rint(accumulator),
            0,
            255,
        ).astype(np.uint8)

        if use_unsharp:
            output = apply_unsharp_mask(
                image=averaged,
                gaussian_sigma=gaussian_sigma,
                amount=unsharp_amount,
            )
        else:
            output = averaged

        output_path = output_dir / f"{frame_path.stem}.png"

        save_png(
            image=output,
            output_path=output_path,
            compression=png_compression,
        )

        if (center_index + 1) % 10 == 0:
            print(
                f"[{method_name}] "
                f"{center_index + 1}/{len(frame_paths)} frames"
            )

    elapsed_time = time.perf_counter() - start_time
    fps = len(frame_paths) / elapsed_time

    return {
        "method": method_name,
        "frame_count": len(frame_paths),
        "elapsed_seconds": elapsed_time,
        "fps": fps,
        "output_directory": str(output_dir),
        "temporal_weights": weights.tolist(),
        "unsharp_enabled": use_unsharp,
        "gaussian_sigma": (
            gaussian_sigma if use_unsharp else None
        ),
        "unsharp_amount": (
            unsharp_amount if use_unsharp else None
        ),
    }


def print_result(result):
    print()
    print("=" * 70)
    print(f"Method:          {result['method']}")
    print(f"Frames:          {result['frame_count']}")
    print(
        f"Elapsed time:    "
        f"{result['elapsed_seconds']:.4f} seconds"
    )
    print(f"End-to-end FPS:  {result['fps']:.4f}")
    print(f"Output:          {result['output_directory']}")
    print("=" * 70)
    print()


def main():
    args = parse_args()

    if args.scale <= 0:
        raise ValueError("--scale must be a positive integer.")

    if args.gaussian_sigma <= 0:
        raise ValueError("--gaussian-sigma must be positive.")

    if args.unsharp_amount < 0:
        raise ValueError("--unsharp-amount cannot be negative.")

    frame_paths = list_input_frames(args.input)
    input_shape = validate_frame_sizes(frame_paths)
    temporal_weights = parse_temporal_weights(args.weights)

    print(f"Input directory: {args.input}")
    print(f"Input frames:    {len(frame_paths)}")
    print(
        f"Input shape:     "
        f"{input_shape[1]}x{input_shape[0]}"
    )
    print(f"Scale factor:    x{args.scale}")
    print(f"Sequence name:   {args.sequence_name}")

    if args.method == "all":
        methods = [
            "bicubic",
            "lanczos",
            "temporal_average",
            "temporal_average_unsharp",
        ]
    else:
        methods = [args.method]

    results = []

    for method in methods:
        output_dir = prepare_output_directory(
            output_root=args.output_root,
            method=method,
            sequence_name=args.sequence_name,
            overwrite=args.overwrite,
        )

        if method == "bicubic":
            result = run_interpolation(
                frame_paths=frame_paths,
                output_dir=output_dir,
                scale=args.scale,
                interpolation=cv2.INTER_CUBIC,
                png_compression=args.png_compression,
                method_name="Bicubic",
            )

        elif method == "lanczos":
            result = run_interpolation(
                frame_paths=frame_paths,
                output_dir=output_dir,
                scale=args.scale,
                interpolation=cv2.INTER_LANCZOS4,
                png_compression=args.png_compression,
                method_name="Lanczos",
            )

        elif method == "temporal_average":
            result = run_temporal_average(
                frame_paths=frame_paths,
                output_dir=output_dir,
                scale=args.scale,
                weights=temporal_weights,
                png_compression=args.png_compression,
                use_unsharp=False,
                gaussian_sigma=args.gaussian_sigma,
                unsharp_amount=args.unsharp_amount,
                method_name="TemporalAverage",
            )

        elif method == "temporal_average_unsharp":
            result = run_temporal_average(
                frame_paths=frame_paths,
                output_dir=output_dir,
                scale=args.scale,
                weights=temporal_weights,
                png_compression=args.png_compression,
                use_unsharp=True,
                gaussian_sigma=args.gaussian_sigma,
                unsharp_amount=args.unsharp_amount,
                method_name="TemporalAverage_Unsharp",
            )

        else:
            raise ValueError(f"Unsupported method: {method}")

        results.append(result)
        print_result(result)

    args.output_root.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = (
        args.output_root
        / f"part1_baselines_{args.sequence_name}_{timestamp}.json"
    )

    summary = {
        "input_directory": str(args.input),
        "input_frame_count": len(frame_paths),
        "input_width": input_shape[1],
        "input_height": input_shape[0],
        "scale": args.scale,
        "sequence_name": args.sequence_name,
        "results": results,
    }

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Run summary saved to: {summary_path}")


if __name__ == "__main__":
    main()