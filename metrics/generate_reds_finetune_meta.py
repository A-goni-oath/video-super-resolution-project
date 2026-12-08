"""Generate the leakage-free REDS fine-tuning split: train 000-018, val 019."""
import os as _release_os

from pathlib import Path
from PIL import Image


GT_ROOT = Path((Path(_release_os.environ["VSR_DATA_ROOT"]) / 'train_sample_sharp'))
LQ_ROOT = Path((Path(_release_os.environ["VSR_DATA_ROOT"]) / 'train_sample_bicubic'))
OUTPUT = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'third_party/BasicSR/basicsr/data/meta_info/meta_info_REDS_train_sample_000_018.txt')
)
TRAIN_SEQUENCES = tuple(f"{index:03d}" for index in range(19))
HELD_OUT_SEQUENCE = "019"
EXPECTED_PER_SEQUENCE = 100


def main():
    lines = []
    for sequence in TRAIN_SEQUENCES:
        gt_files = sorted((GT_ROOT / sequence).glob("*.png"))
        lq_files = sorted((LQ_ROOT / sequence).glob("*.png"))
        if len(gt_files) != EXPECTED_PER_SEQUENCE or len(lq_files) != EXPECTED_PER_SEQUENCE:
            raise ValueError(
                f"{sequence}: expected 100 GT/LQ files, got "
                f"{len(gt_files)}/{len(lq_files)}"
            )
        if [path.name for path in gt_files] != [path.name for path in lq_files]:
            raise ValueError(f"Filename mismatch in sequence {sequence}")
        for gt_path, lq_path in zip(gt_files, lq_files):
            with Image.open(gt_path) as gt_image, Image.open(lq_path) as lq_image:
                if gt_image.mode != "RGB" or gt_image.size != (1280, 720):
                    raise ValueError(f"Expected RGB 1280x720 GT: {gt_path}")
                if lq_image.mode != "RGB" or lq_image.size != (320, 180):
                    raise ValueError(f"Expected RGB 320x180 LQ: {lq_path}")
            lines.append(f"{sequence}/{gt_path.name} (720,1280,3)")

    held_out_gt = sorted((GT_ROOT / HELD_OUT_SEQUENCE).glob("*.png"))
    held_out_lq = sorted((LQ_ROOT / HELD_OUT_SEQUENCE).glob("*.png"))
    if len(held_out_gt) != 100 or len(held_out_lq) != 100:
        raise ValueError("Held-out sequence 019 must contain 100 GT/LQ pairs")
    if any(line.startswith(f"{HELD_OUT_SEQUENCE}/") for line in lines):
        raise RuntimeError("Held-out sequence 019 leaked into the training metadata")
    if len(lines) != 1900:
        raise RuntimeError(f"Expected 1900 training entries, got {len(lines)}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"Wrote {len(lines)} training pairs to {OUTPUT}")
    print(f"Training sequences: {TRAIN_SEQUENCES[0]}-{TRAIN_SEQUENCES[-1]}")
    print(f"Held-out validation sequence: {HELD_OUT_SEQUENCE} (100 pairs)")
    print(f"First: {lines[0]}")
    print(f"Last:  {lines[-1]}")


if __name__ == "__main__":
    main()
