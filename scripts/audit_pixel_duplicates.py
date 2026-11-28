"""Audit exact pixel duplicates in BreakHis RGB images.

Hashes decoded RGB pixel arrays rather than encoded file bytes, so identical
images are detected even when their PNG metadata or compression differs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from medadapt.datasets.metadata import find_image_files, parse_breakhis_filename  # noqa: E402


def rgb_pixel_sha256(path: Path) -> str:
    """Hash dimensions and decoded RGB bytes."""
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
        digest = hashlib.sha256()
        digest.update(f"{image.width}x{image.height}|RGB|".encode("ascii"))
        digest.update(image.tobytes())
    return digest.hexdigest()


def audit_pixel_duplicates(root: Path, output_dir: Path) -> dict:
    image_paths = find_image_files(root)
    if not image_paths:
        raise RuntimeError(f"No image files found under {root}")

    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    subtype_folder_code_counts: Counter[str] = Counter()
    folder_code_mismatches = []

    print(f"Images to inspect: {len(image_paths)}", flush=True)
    for index, path in enumerate(image_paths, start=1):
        relative = path.relative_to(root).as_posix()
        parts = Path(relative).parts
        class_folder = parts[0].lower() if parts else ""
        subtype_folder = parts[2].lower() if len(parts) > 2 else ""

        parsed = parse_breakhis_filename(path.name)
        if parsed is None:
            raise ValueError(f"Unrecognized BreakHis filename: {relative}")

        subtype_code = str(parsed["subtype_code"])
        subtype_name = str(parsed["subtype_name"])
        folder_key = f"{subtype_folder}:{subtype_code}"
        subtype_folder_code_counts[folder_key] += 1

        if subtype_folder and subtype_folder != subtype_name:
            folder_code_mismatches.append({
                "image_path": relative,
                "subtype_folder": subtype_folder,
                "subtype_code": subtype_code,
                "parsed_subtype": subtype_name,
            })

        digest = rgb_pixel_sha256(path)
        groups[digest].append({
            "image_path": relative,
            "class": class_folder,
            "subtype": subtype_name,
            "subtype_code": subtype_code,
            "patient_id": str(parsed["patient_id"]),
        })

        if index % 500 == 0 or index == len(image_paths):
            print(f"Processed {index}/{len(image_paths)}", flush=True)

    duplicate_rows = []
    duplicate_groups = {
        digest: members for digest, members in groups.items() if len(members) > 1
    }

    for digest, members in sorted(duplicate_groups.items()):
        group_size = len(members)
        for member in sorted(members, key=lambda item: item["image_path"]):
            duplicate_rows.append({
                "sha256_rgb": digest,
                "duplicate_group_size": group_size,
                "class": member["class"],
                "subtype": member["subtype"],
                "image_path": member["image_path"],
            })

    cross_subtype = sum(
        len({member["subtype_code"] for member in members}) > 1
        for members in duplicate_groups.values()
    )
    cross_class = sum(
        len({member["class"] for member in members}) > 1
        for members in duplicate_groups.values()
    )
    cross_patient = sum(
        len({member["patient_id"] for member in members}) > 1
        for members in duplicate_groups.values()
    )

    summary = {
        "images_scanned": len(image_paths),
        "unique_pixel_hashes": len(groups),
        "duplicate_groups": len(duplicate_groups),
        "images_in_duplicate_groups": len(duplicate_rows),
        "redundant_copies": sum(
            len(members) - 1 for members in duplicate_groups.values()
        ),
        "cross_subtype_duplicate_groups": cross_subtype,
        "cross_class_duplicate_groups": cross_class,
        "cross_patient_duplicate_groups": cross_patient,
        "subtype_folder_code_mismatch_count": len(folder_code_mismatches),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    duplicate_path = output_dir / "pixel_duplicates.csv"
    with duplicate_path.open("w", newline="", encoding="utf-8-sig") as handle:
        fields = [
            "sha256_rgb", "duplicate_group_size", "class", "subtype", "image_path"
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(duplicate_rows)

    (output_dir / "pixel_duplicate_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (output_dir / "pixel_duplicate_folder_mismatches.json").write_text(
        json.dumps(folder_code_mismatches, indent=2), encoding="utf-8"
    )

    print("\n=== PIXEL DUPLICATE SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/dataset_audit")
    )
    args = parser.parse_args()
    summary = audit_pixel_duplicates(args.root.resolve(), args.output_dir.resolve())
    if summary["cross_class_duplicate_groups"] != 0:
        raise RuntimeError(
            "Exact-pixel duplicate groups cross binary classes; "
            "automatic deduplication must stop."
        )
    if summary["cross_patient_duplicate_groups"] != 0:
        raise RuntimeError(
            "Exact-pixel duplicate groups cross patient identifiers; "
            "resolve group identity before deduplication."
        )
    if summary["subtype_folder_code_mismatch_count"] != 0:
        raise RuntimeError("Subtype folder and filename codes do not agree.")


if __name__ == "__main__":
    main()
