"""Merge incremental EDSR-Finetuned-10k metrics into the REDS4 master tables."""
import os as _release_os

from pathlib import Path
import csv
import json


ROOT = Path((Path(_release_os.environ["VSR_PROJECT_ROOT"]) / 'metrics'))
METHOD = "EDSR-Finetuned-10k"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def merge_csv(master, incremental):
    old_rows = [row for row in read_csv(master) if row["method"] != METHOD]
    new_rows = [row for row in read_csv(incremental) if row["method"] == METHOD]
    if not new_rows:
        raise ValueError(f"No {METHOD} rows in {incremental}")
    rows = old_rows + new_rows
    with master.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(old_rows), len(new_rows)


def merge_json(master, incremental, array_keys):
    base = json.loads(master.read_text(encoding="utf-8-sig"))
    extra = json.loads(incremental.read_text(encoding="utf-8-sig"))
    for key in array_keys:
        base[key] = [row for row in base[key] if row["method"] != METHOD]
        base[key].extend(row for row in extra[key] if row["method"] == METHOD)
    master.write_text(json.dumps(base, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    spatial_master = ROOT / "results_REDS4"
    spatial_extra = ROOT / "results_REDS4_FT10k"
    temporal_master = ROOT / "tlpips_results_REDS4"
    temporal_extra = ROOT / "tlpips_results_REDS4_FT10k"

    for name in ("per_frame_metrics.csv", "per_sequence_summary.csv", "overall_400frames_summary.csv"):
        counts = merge_csv(spatial_master / name, spatial_extra / name)
        print(f"Merged {name}: retained {counts[0]}, added {counts[1]}")
    merge_json(
        spatial_master / "summary.json",
        spatial_extra / "summary.json",
        ("per_sequence", "overall_400frames"),
    )

    for name in (
        "per_pair_tlpips.csv",
        "per_sequence_tlpips_summary.csv",
        "overall_396pairs_tlpips_summary.csv",
    ):
        counts = merge_csv(temporal_master / name, temporal_extra / name)
        print(f"Merged {name}: retained {counts[0]}, added {counts[1]}")
    merge_json(
        temporal_master / "tlpips_summary.json",
        temporal_extra / "tlpips_summary.json",
        ("per_sequence", "overall_396pairs"),
    )


if __name__ == "__main__":
    main()
