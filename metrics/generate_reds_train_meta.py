"""Validate the REDS training sample and generate BasicSR meta information."""
import os as _release_os

from pathlib import Path
from PIL import Image


GT_ROOT = Path((Path(_release_os.environ["VSR_DATA_ROOT"]) / 'train_sample_sharp'))
LQ_ROOT = Path((Path(_release_os.environ["VSR_DATA_ROOT"]) / 'train_sample_bicubic'))
OUTPUT = Path(
    (Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'third_party/BasicSR/basicsr/data/meta_info/meta_info_REDS_train_sample.txt')
)
EXPECTED_SEQUENCES = 20
EXPECTED_PER_SEQUENCE = 100


def main():
    sequence_dirs = sorted(path for path in GT_ROOT.iterdir() if path.is_dir())
    if len(sequence_dirs) != EXPECTED_SEQUENCES:
        raise ValueError(f"Expected {EXPECTED_SEQUENCES} GT sequences, found {len(sequence_dirs)}")

    lines = []
    for sequence_dir in sequence_dirs:
        gt_files = sorted(sequence_dir.glob("*.png"))
        lq_dir = LQ_ROOT / sequence_dir.name
        lq_files = sorted(lq_dir.glob("*.png"))
        if len(gt_files) != EXPECTED_PER_SEQUENCE or len(lq_files) != EXPECTED_PER_SEQUENCE:
            raise ValueError(
                f"{sequence_dir.name}: expected 100 GT/LQ files, got "
                f"{len(gt_files)}/{len(lq_files)}"
            )
        if [p.name for p in gt_files] != [p.name for p in lq_files]:
            raise ValueError(f"Filename mismatch in sequence {sequence_dir.name}")
        for gt_path, lq_path in zip(gt_files, lq_files):
            with Image.open(gt_path) as gt_image, Image.open(lq_path) as lq_image:
                if gt_image.mode != "RGB" or gt_image.size != (1280, 720):
                    raise ValueError(f"Expected RGB 1280x720 GT: {gt_path}")
                if lq_image.mode != "RGB" or lq_image.size != (320, 180):
                    raise ValueError(f"Expected RGB 320x180 LQ: {lq_path}")
            lines.append(f"{sequence_dir.name}/{gt_path.name} (720,1280,3)")

    if len(lines) != EXPECTED_SEQUENCES * EXPECTED_PER_SEQUENCE:
        raise RuntimeError(f"Expected 2000 entries, got {len(lines)}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"Wrote {len(lines)} validated pairs to {OUTPUT}")
    print(f"First: {lines[0]}")
    print(f"Last:  {lines[-1]}")


if __name__ == "__main__":
    main()
