import os as _release_os
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


# 需要比较的帧号
FRAME_ID = 89
FRAME_NAME = f"{FRAME_ID:08d}"

# 输出目录
OUTPUT_DIR = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'visualization/comparisons')
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 各方法结果目录
METHOD_DIRS = {
    "Bicubic": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/part1/bicubic/REDS_000')
    ),
    "Lanczos": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/part1/lanczos/REDS_000')
    ),
    "EDSR": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'third_party/BasicSR/results/course_EDSR_Mx4_REDS000/visualization/REDS000')
    ),
    "EDVR": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'third_party/BasicSR/results/course_EDVR_REDS1_x4/visualization/REDS4/000')
    ),
    "Temporal Average": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/part1/temporal_average/REDS_000')
    ),
    "TempAvg + Unsharp": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/part1/temporal_average_unsharp/REDS_000')
    ),
    "TecoGAN": Path(
        (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'results/tecogan/REDS_000')
    ),
    "GT": Path(
        (Path(_release_os.environ["VSR_DATA_ROOT"]) / 'val_sharp/000')
    ),
}


def find_frame(folder: Path, frame_name: str) -> Path:
    """根据8位帧号匹配不同方法的文件名。"""
    matches = sorted(folder.glob(f"*{frame_name}*.png"))

    if len(matches) != 1:
        raise RuntimeError(
            f"{folder}: expected one match for {frame_name}, "
            f"found {len(matches)}"
        )

    return matches[0]


def load_images():
    images = {}

    for method, folder in METHOD_DIRS.items():
        path = find_frame(folder, FRAME_NAME)
        images[method] = Image.open(path).convert("RGB")
        print(f"{method:20s}: {path.name}")

    return images


def make_grid(images, output_name, crop_box=None):
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(16, 8),
        constrained_layout=True,
    )

    for axis, (method, image) in zip(axes.flat, images.items()):
        display_image = image

        if crop_box is not None:
            display_image = image.crop(crop_box)

        axis.imshow(display_image)
        axis.set_title(method, fontsize=15)
        axis.axis("off")

    fig.savefig(
        OUTPUT_DIR / output_name,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.05,
    )
    plt.close(fig)


def main():
    images = load_images()

    # 完整画面对比
    make_grid(
        images,
        f"frame_{FRAME_NAME}_full_comparison.png",
    )

    # 人物运动区域
    make_grid(
        images,
        f"frame_{FRAME_NAME}_crop_people.png",
        crop_box=(620, 140, 1060, 680),
    )

    # 文字、建筑和墙面纹理区域
    make_grid(
        images,
        f"frame_{FRAME_NAME}_crop_texture.png",
        crop_box=(70, 180, 480, 650),
    )

    print(f"\nSaved comparison figures to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()