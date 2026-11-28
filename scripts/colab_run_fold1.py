"""Self-contained Colab workflow for the first reportable MedAdapt run.

This script downloads the official BreakHis archive, audits it, builds the
pixel-deduplicated manifest and patient-grouped folds, runs tests, trains one
ImageNet-pretrained ResNet-18 outer fold, and packages only experiment outputs.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = Path("/content")
ARCHIVE = WORK_ROOT / "BreaKHis_v1.tar.gz"
EXTRACT_DIR = WORK_ROOT / "breakhis"
OUTPUTS = REPO_ROOT / "outputs"
DATASET_ROOT: Path | None = None

OFFICIAL_URLS = [
    "http://www.inf.ufpr.br/vri/databases/BreaKHis_v1.tar.gz",
    "https://www.inf.ufpr.br/lesoliveira/download/BreaKHis_v1.tar.gz",
]


def run(command: list[str], *, cwd: Path = REPO_ROOT) -> None:
    print("\n$", " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def ensure_runtime() -> None:
    import torch
    import torchvision

    print("Python:", sys.version)
    print("PyTorch:", torch.__version__)
    print("TorchVision:", torchvision.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not enabled. In Colab select Runtime > Change runtime type "
            "> T4 GPU, reconnect, then run this workflow again."
        )

    device_name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print("GPU:", device_name)
    print(f"GPU memory: {total_gb:.2f} GiB")
    if "T4" not in device_name.upper():
        print("WARNING: Runtime is not a Tesla T4; proceeding with the available CUDA GPU.")

    free_gb = shutil.disk_usage(WORK_ROOT).free / (1024 ** 3)
    print(f"Free disk space: {free_gb:.1f} GiB")
    if free_gb < 15:
        raise RuntimeError(
            f"Only {free_gb:.1f} GiB free. At least 15 GiB is recommended "
            "for the BreakHis archive, extraction, and checkpoints."
        )


def valid_archive(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1_000_000_000:
        return False
    try:
        with tarfile.open(path, "r:gz") as archive:
            return any(member.isfile() for member in archive.getmembers())
    except (tarfile.TarError, OSError):
        return False


def download_and_extract() -> Path:
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    if not valid_archive(ARCHIVE):
        if ARCHIVE.exists():
            ARCHIVE.unlink()

        downloaded = False
        for url in OFFICIAL_URLS:
            print(f"\nDownloading BreakHis from: {url}", flush=True)
            result = subprocess.run(
                [
                    "wget", "-c", "--tries=5", "--timeout=60",
                    "--show-progress", "-O", str(ARCHIVE), url,
                ],
                check=False,
            )
            if result.returncode == 0 and valid_archive(ARCHIVE):
                downloaded = True
                break
            if ARCHIVE.exists():
                ARCHIVE.unlink()

        if not downloaded:
            raise RuntimeError(
                "Could not download a valid BreakHis archive from the official "
                "UFPR links. Check Colab internet access and rerun."
            )
    else:
        print("Using the valid BreakHis archive already present in this runtime.")

    if not any(EXTRACT_DIR.rglob("histology_slides")):
        print("\nExtracting BreakHis archive. This may take several minutes.")
        with tarfile.open(ARCHIVE, "r:gz") as archive:
            archive.extractall(EXTRACT_DIR, filter="data")

    matches = [
        path for path in EXTRACT_DIR.rglob("breast")
        if path.is_dir()
        and path.name == "breast"
        and path.parent.name == "histology_slides"
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "Expected exactly one histology_slides/breast directory; "
            f"found {len(matches)}: {matches}"
        )

    root = matches[0]
    images = list(root.rglob("*.png")) + list(root.rglob("*.jpg")) + list(root.rglob("*.jpeg"))
    print("BreakHis root:", root)
    print("Extracted image files:", len(images))
    if len(images) != 7909:
        raise RuntimeError(
            f"Expected 7,909 PNG/JPG/JPEG files; found {len(images)}. "
            "Do not train on an unexpected or partial archive."
        )
    return root


def prepare_data(root: Path) -> None:
    audit_dir = OUTPUTS / "dataset_audit"
    dedup_dir = OUTPUTS / "deduplicated"
    split_dir = OUTPUTS / "splits"

    run([
        sys.executable, "scripts/audit_breakhis.py",
        "--root", str(root),
        "--output-dir", str(audit_dir),
    ])
    summary = json.loads((audit_dir / "summary.json").read_text(encoding="utf-8"))
    if (
        summary.get("total_image_files") != 7909
        or summary.get("parsed_images") != 7909
        or summary.get("readable_images") != 7909
        or summary.get("unreadable_images") != 0
        or summary.get("parent_class_mismatches")
    ):
        raise RuntimeError(
            "BreakHis metadata/image audit did not meet the verified dataset "
            f"expectations: {json.dumps(summary, indent=2)}"
        )

    run([
        sys.executable, "scripts/audit_pixel_duplicates.py",
        "--root", str(root),
        "--output-dir", str(audit_dir),
    ])
    pixel_summary = json.loads(
        (audit_dir / "pixel_duplicate_summary.json").read_text(encoding="utf-8")
    )
    expected_pixel = {
        "images_scanned": 7909,
        "unique_pixel_hashes": 7784,
        "duplicate_groups": 125,
        "redundant_copies": 125,
        "cross_subtype_duplicate_groups": 123,
        "cross_class_duplicate_groups": 0,
        "cross_patient_duplicate_groups": 0,
        "subtype_folder_code_mismatch_count": 0,
    }
    for key, expected in expected_pixel.items():
        actual = pixel_summary.get(key)
        if actual != expected:
            raise RuntimeError(
                f"Pixel duplicate audit mismatch for {key}: "
                f"expected {expected}, found {actual}. Stop and inspect."
            )

    run([
        sys.executable, "scripts/duplicate_manifest.py",
        "--manifest", str(audit_dir / "manifest.csv"),
        "--duplicates", str(audit_dir / "pixel_duplicates.csv"),
        "--output-dir", str(dedup_dir),
    ])
    dedup_summary = json.loads(
        (dedup_dir / "deduplication_summary.json").read_text(encoding="utf-8")
    )
    expected_dedup = {
        "original_images": 7909,
        "duplicate_groups": 125,
        "redundant_images_removed": 125,
        "binary_deduplicated_images": 7784,
        "ambiguous_subtype_groups": 123,
        "subtype_unambiguous_images": 7661,
        "patient_groups_binary": 81,
        "patient_groups_subtype": 80,
    }
    for key, expected in expected_dedup.items():
        if dedup_summary.get(key) != expected:
            raise RuntimeError(
                f"Deduplication mismatch for {key}: expected {expected}, "
                f"found {dedup_summary.get(key)}."
            )

    run([
        sys.executable, "scripts/create_splits.py",
        "--manifest", str(dedup_dir / "breakhis_binary_deduplicated.csv"),
        "--output", str(split_dir / "breakhis_binary_5fold.csv"),
        "--n-splits", "5",
        "--seed", "42",
    ])
    print("\nDataset audit, pixel deduplication, and five-fold generation passed.")


def run_tests() -> None:
    run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])


def train_fold_one(root: Path) -> Path:
    run_dir = (
        OUTPUTS / "experiments"
        / "resnet18_fold1_patient_class_balanced_seed42"
    )
    results_path = run_dir / "results.json"
    checkpoint_path = run_dir / "best_model.pt"

    # Recover an already completed run rather than spending GPU time training
    # it again when only the final audit/package step had failed.
    if results_path.is_file() and checkpoint_path.is_file():
        print(
            "\\nFound an existing Fold 1 checkpoint and results file. "
            "Validating and reusing them; training will not be repeated.",
            flush=True,
        )
    else:
        run([
            sys.executable, "scripts/train_resnet18.py",
            "--root", str(root),
            "--fold-csv", str(OUTPUTS / "splits" / "breakhis_binary_5fold.csv"),
            "--fold", "1",
            "--sampling", "patient_class_balanced",
            "--epochs", "20",
            "--batch-size", "32",
            "--patience", "5",
            "--num-workers", "2",
            "--seed", "42",
            "--image-size", "224",
            "--device", "cuda",
            "--pretrained",
            "--output", str(OUTPUTS / "experiments"),
        ])

    if not results_path.is_file():
        raise RuntimeError(f"Training did not create {results_path}")
    if not checkpoint_path.is_file():
        raise RuntimeError(f"Training checkpoint is missing: {checkpoint_path}")

    results = json.loads(results_path.read_text(encoding="utf-8"))
    if results.get("is_smoke_test") is not False:
        raise RuntimeError("Unexpected smoke-test results; refusing to package.")
    if results.get("image_level_test_metrics") is None:
        raise RuntimeError("Full outer-test image metrics are missing.")
    if results.get("patient_level_test_metrics") is None:
        raise RuntimeError("Full outer-test patient metrics are missing.")

    # Derive coverage from the exact split CSV generated in this runtime.
    # Do not hard-code image counts: StratifiedGroupKFold allocations can
    # differ across scikit-learn releases.
    import csv

    split_path = OUTPUTS / "splits" / "breakhis_binary_5fold.csv"
    with split_path.open("r", newline="", encoding="utf-8-sig") as handle:
        split_rows = list(csv.DictReader(handle))
    expected_test_rows = [
        row for row in split_rows
        if row["fold"] == "1" and row["split"] == "test"
    ]
    expected_test_images = len(expected_test_rows)
    expected_test_patients = len({
        row["patient_id"] for row in expected_test_rows
    })
    expected_test_classes = {
        str(label): sum(row["label"] == str(label) for row in expected_test_rows)
        for label in (0, 1)
    }

    image_metrics = results["image_level_test_metrics"]
    patient_metrics = results["patient_level_test_metrics"]
    if image_metrics.get("n_samples") != expected_test_images:
        raise RuntimeError(
            "Test image coverage does not match the current Fold 1 split: "
            f"expected {expected_test_images}, found {image_metrics.get('n_samples')}."
        )
    if patient_metrics.get("n_samples") != expected_test_patients:
        raise RuntimeError(
            "Test patient coverage does not match the current Fold 1 split: "
            f"expected {expected_test_patients}, found {patient_metrics.get('n_samples')}."
        )
    if image_metrics.get("n_benign") != expected_test_classes["0"]:
        raise RuntimeError("Benign image count does not match the Fold 1 split.")
    if image_metrics.get("n_malignant") != expected_test_classes["1"]:
        raise RuntimeError("Malignant image count does not match the Fold 1 split.")

    print(
        "Validated full Fold 1 test coverage:",
        f"{expected_test_images} images, {expected_test_patients} patients,",
        f"class counts={expected_test_classes}",
        flush=True,
    )
    return run_dir


def package_results(run_dir: Path) -> Path:
    package_path = WORK_ROOT / "medadapt_fold1_patient_balanced_results.zip"
    include_paths = [
        run_dir,
        OUTPUTS / "dataset_audit" / "summary.json",
        OUTPUTS / "dataset_audit" / "pixel_duplicate_summary.json",
        OUTPUTS / "deduplicated" / "deduplication_summary.json",
        OUTPUTS / "splits" / "breakhis_binary_5fold.csv",
    ]
    with zipfile.ZipFile(
        package_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as archive:
        for item in include_paths:
            if item.is_dir():
                for path in item.rglob("*"):
                    if path.is_file():
                        archive.write(path, path.relative_to(REPO_ROOT))
            elif item.is_file():
                archive.write(item, item.relative_to(REPO_ROOT))

    print("\n=== AUTOMATED RUN COMPLETE ===")
    print("Experiment directory:", run_dir)
    print("Results package:", package_path)
    print("The archive contains model/checkpoint/CSV/JSON results and split metadata.")
    print("The original BreakHis image dataset is not included in the archive.")
    return package_path


def main() -> None:
    ensure_runtime()
    print("\n=== 1/5 DOWNLOAD AND EXTRACT ===")
    root = download_and_extract()
    print("\n=== 2/5 AUDIT, DEDUPLICATE, AND GENERATE FOLDS ===")
    prepare_data(root)
    print("\n=== 3/5 RUN UNIT TESTS ===")
    run_tests()
    print("\n=== 4/5 TRAIN AND EVALUATE RESNET-18, FOLD 1 ===")
    run_dir = train_fold_one(root)
    print("\n=== 5/5 PACKAGE RESULTS ===")
    package_results(run_dir)


if __name__ == "__main__":
    main()
