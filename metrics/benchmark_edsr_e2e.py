"""Standardized end-to-end EDSR speed benchmark.

The timed region matches the Part 1 baselines:
    read each LR PNG + process/infer + write each HR PNG.

Model construction, checkpoint loading, and warm-up are measured separately and
excluded from the reported end-to-end FPS.
"""
import os as _release_os

from pathlib import Path
import argparse
import json
import platform
import subprocess
import time
from datetime import datetime

import cv2
import numpy as np
import torch

from basicsr.archs.edsr_arch import EDSR
from basicsr.utils.img_util import tensor2img


DEFAULT_INPUT = Path(
    (Path(_release_os.environ["VSR_DATA_ROOT"]) / 'val_sharp_bicubic/000')
)
DEFAULT_OUTPUT = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/speed_benchmark/edsr/REDS_000')
)
DEFAULT_CHECKPOINT = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'third_party/BasicSR/experiments/pretrained_models/EDSR/EDSR_Mx4_f64b16_DIV2K_official-0c287733.pth')
)
DEFAULT_JSON = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'metrics/speed_results/EDSR_REDS000_end_to_end_speed.json')
)
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure EDSR read + inference + PNG-write speed."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--expected-frames", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--png-compression", type=int, default=3, choices=range(10))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--model-size", choices=("M", "L"), default="M")
    return parser.parse_args()


def list_frames(folder: Path, expected_frames: int):
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    files = sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if len(files) != expected_frames:
        raise ValueError(
            f"Expected {expected_frames} input frames, found {len(files)} in {folder}"
        )
    return files


def query_gpu(device):
    result = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "driver_version": None,
        "gpu_memory_mib": None,
    }
    if device.type != "cuda":
        return result
    try:
        command = [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
            f"--id={device.index or 0}",
        ]
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        name, driver, memory = [item.strip() for item in completed.stdout.splitlines()[0].split(",")]
        result.update(
            {
                "gpu_name": name,
                "driver_version": driver,
                "gpu_memory_mib": int(memory),
            }
        )
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    return result


def build_model(checkpoint: Path, device, model_size: str):
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    spec = {
        "M": {"num_feat": 64, "num_block": 16, "res_scale": 1.0},
        "L": {"num_feat": 256, "num_block": 32, "res_scale": 0.1},
    }[model_size]
    model = EDSR(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=spec["num_feat"],
        num_block=spec["num_block"],
        upscale=4,
        res_scale=spec["res_scale"],
        img_range=255.0,
        rgb_mean=(0.4488, 0.4371, 0.4040),
    )
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint_data["params"], strict=True)
    return model.eval().to(device)


def read_input(path: Path):
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise OSError(f"Failed to read image: {path}")
    if image_bgr.shape != (180, 320, 3):
        raise ValueError(f"Expected 320x180 BGR input, got {image_bgr.shape}: {path}")
    return image_bgr


def to_input_tensor(image_bgr: np.ndarray, device):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(image_rgb.transpose(2, 0, 1)).float().div_(255.0)
    return tensor.unsqueeze(0).to(device)


def infer(model, image_bgr, device):
    input_tensor = to_input_tensor(image_bgr, device)
    with torch.inference_mode():
        output_tensor = model(input_tensor)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    output_bgr = tensor2img(output_tensor, rgb2bgr=True, out_type=np.uint8)
    if output_bgr.shape != (720, 1280, 3):
        raise ValueError(f"Unexpected output shape: {output_bgr.shape}")
    return output_bgr


def main():
    args = parse_args()
    frame_paths = list_frames(args.input, args.expected_frames)
    args.output.mkdir(parents=True, exist_ok=True)
    args.json_output.parent.mkdir(parents=True, exist_ok=True)

    existing = sorted(args.output.glob("*.png"))
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Output contains {len(existing)} PNG files; use --overwrite: {args.output}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the standardized EDSR benchmark")
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    gpu_info = query_gpu(device)

    model_load_start = time.perf_counter()
    model = build_model(args.checkpoint, device, args.model_size)
    torch.cuda.synchronize(device)
    model_load_seconds = time.perf_counter() - model_load_start

    # Warm-up uses the first real input but does not save output and is not timed
    # as part of the reported end-to-end benchmark.
    warmup_image = read_input(frame_paths[0])
    warmup_start = time.perf_counter()
    for _ in range(args.warmup):
        infer(model, warmup_image, device)
    torch.cuda.synchronize(device)
    warmup_seconds = time.perf_counter() - warmup_start
    torch.cuda.reset_peak_memory_stats(device)

    read_seconds = 0.0
    inference_postprocess_seconds = 0.0
    write_seconds = 0.0
    per_frame_seconds = []

    torch.cuda.synchronize(device)
    benchmark_start = time.perf_counter()

    for index, frame_path in enumerate(frame_paths):
        frame_start = time.perf_counter()

        component_start = time.perf_counter()
        image_bgr = read_input(frame_path)
        read_seconds += time.perf_counter() - component_start

        component_start = time.perf_counter()
        output_bgr = infer(model, image_bgr, device)
        inference_postprocess_seconds += time.perf_counter() - component_start

        output_path = args.output / f"{frame_path.stem}.png"
        component_start = time.perf_counter()
        saved = cv2.imwrite(
            str(output_path),
            output_bgr,
            [cv2.IMWRITE_PNG_COMPRESSION, args.png_compression],
        )
        if not saved:
            raise OSError(f"Failed to write image: {output_path}")
        write_seconds += time.perf_counter() - component_start

        per_frame_seconds.append(time.perf_counter() - frame_start)
        if (index + 1) % 10 == 0:
            print(f"[EDSR benchmark] {index + 1}/{len(frame_paths)} frames", flush=True)

    torch.cuda.synchronize(device)
    end_to_end_seconds = time.perf_counter() - benchmark_start
    frame_count = len(frame_paths)
    average_seconds = end_to_end_seconds / frame_count

    result = {
        "method": "EDSR_Mx4_f64b16" if args.model_size == "M" else "EDSR_Lx4_f256b32",
        "model_size": args.model_size,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "sequence": "REDS_000",
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "timing_definition": "read LR frame + EDSR inference/postprocess + save HR PNG",
        "excluded_from_end_to_end": [
            "model construction",
            "checkpoint loading",
            "warm-up",
        ],
        "frame_count": frame_count,
        "input_resolution": "320x180",
        "output_resolution": "1280x720",
        "scale": 4,
        "png_compression": args.png_compression,
        "model_load_seconds_excluded": model_load_seconds,
        "warmup_iterations": args.warmup,
        "warmup_seconds_excluded": warmup_seconds,
        "end_to_end_seconds": end_to_end_seconds,
        "average_seconds_per_frame": average_seconds,
        "average_milliseconds_per_frame": average_seconds * 1000.0,
        "fps": frame_count / end_to_end_seconds,
        "peak_gpu_memory_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        "peak_gpu_memory_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024 ** 2),
        "per_frame_seconds_mean": float(np.mean(per_frame_seconds)),
        "per_frame_seconds_std": float(np.std(per_frame_seconds)),
        "component_seconds": {
            "read": read_seconds,
            "inference_and_postprocess": inference_postprocess_seconds,
            "png_write": write_seconds,
        },
        "input_directory": str(args.input),
        "output_directory": str(args.output),
        "checkpoint": str(args.checkpoint),
        "hardware": gpu_info,
        "software": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "opencv": cv2.__version__,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        },
    }

    with args.json_output.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    print("\nStandardized EDSR end-to-end speed", flush=True)
    print("=" * 72, flush=True)
    print(f"Frames:                 {frame_count}", flush=True)
    print(f"Input -> output:        320x180 -> 1280x720", flush=True)
    print(f"GPU:                    {gpu_info['gpu_name']}", flush=True)
    print(f"End-to-end time:        {end_to_end_seconds:.6f} s", flush=True)
    print(f"Average time per frame: {average_seconds:.6f} s ({average_seconds * 1000:.3f} ms)", flush=True)
    print(f"End-to-end FPS:         {frame_count / end_to_end_seconds:.4f}", flush=True)
    print(f"Peak GPU allocated:     {result['peak_gpu_memory_allocated_mib']:.2f} MiB", flush=True)
    print(f"Peak GPU reserved:      {result['peak_gpu_memory_reserved_mib']:.2f} MiB", flush=True)
    print(f"Read time:              {read_seconds:.6f} s", flush=True)
    print(f"Inference/postprocess:  {inference_postprocess_seconds:.6f} s", flush=True)
    print(f"PNG write time:         {write_seconds:.6f} s", flush=True)
    print(f"JSON result:            {args.json_output}", flush=True)


if __name__ == "__main__":
    main()
