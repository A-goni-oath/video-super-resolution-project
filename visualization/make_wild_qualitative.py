import os as _release_os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt


VIDEO_DIR = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'videos/wild_video')
)

OUTPUT_DIR = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'visualization/wild_comparison')
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Python/OpenCV 的帧号从 0 开始。
# 对应约 1 秒、3 秒和 5 秒。
FRAME_IDS = [30, 90, 150]

# Original Capture + 7 种方法
METHODS = {
    "Original Capture": VIDEO_DIR / "OriginalCapture.mp4",
    "Bicubic": VIDEO_DIR / "Bicubic.mp4",
    "Lanczos": VIDEO_DIR / "Lanczos.mp4",
    "Temporal Average": VIDEO_DIR / "TemporalAverage.mp4",
    "TempAvg + Unsharp": VIDEO_DIR / "TemporalAverage_Unsharp.mp4",
    "EDSR": VIDEO_DIR / "EDSR.mp4",
    "EDVR": VIDEO_DIR / "EDVR.mp4",
    "TecoGAN": VIDEO_DIR / "TecoGAN.mp4",
}


def read_frame(video_path: Path, frame_id: int):
    """从视频中读取指定帧，并转换为 RGB。"""
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_id >= total_frames:
        capture.release()
        raise ValueError(
            f"{video_path.name} contains {total_frames} frames, "
            f"but frame {frame_id} was requested."
        )

    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    success, frame_bgr = capture.read()
    capture.release()

    if not success:
        raise RuntimeError(
            f"Cannot read frame {frame_id} from {video_path}"
        )

    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def make_comparison(crop_box=None, output_name="wild_comparison.png"):
    """
    crop_box 格式：
    (x1, y1, x2, y2)

    crop_box=None 表示显示完整画面。
    """
    rows = len(METHODS)
    columns = len(FRAME_IDS)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(12, 18),
        squeeze=False,
    )

    for row, (method, video_path) in enumerate(METHODS.items()):
        for column, frame_id in enumerate(FRAME_IDS):
            image = read_frame(video_path, frame_id)

            if crop_box is not None:
                x1, y1, x2, y2 = crop_box
                image = image[y1:y2, x1:x2]

            axis = axes[row, column]
            axis.imshow(image)
            axis.set_xticks([])
            axis.set_yticks([])

            # 第一行显示帧号和时间。
            if row == 0:
                axis.set_title(
                    f"Frame {frame_id} ({frame_id / 30:.1f} s)",
                    fontsize=13,
                    pad=8,
                )

            # 第一列显示方法名称。
            if column == 0:
                axis.set_ylabel(
                    method,
                    fontsize=12,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=12,
                )

            # 给每个画面添加细边框。
            for spine in axis.spines.values():
                spine.set_linewidth(0.6)
                spine.set_color("black")

            print(f"Loaded {method:22s} frame {frame_id}")

    fig.subplots_adjust(
        left=0.16,
        right=0.995,
        top=0.97,
        bottom=0.01,
        wspace=0.015,
        hspace=0.04,
    )

    output_path = OUTPUT_DIR / output_name

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.03,
        facecolor="white",
    )

    # 同时保存 PDF，写报告时更加清晰。
    pdf_path = output_path.with_suffix(".pdf")
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.03,
        facecolor="white",
    )

    plt.close(fig)

    print(f"\nSaved PNG: {output_path}")
    print(f"Saved PDF: {pdf_path}")


def main():
    # 版本一：完整画面
    make_comparison(
        crop_box=None,
        output_name="wild_qualitative_full.png",
    )

    # 版本二：中央纹理区域放大。
    # 原视频为 1280×720，裁剪区域为 640×360。
    make_comparison(
        crop_box=(320, 90, 960, 450),
        output_name="wild_qualitative_crop.png",
    )


if __name__ == "__main__":
    main()