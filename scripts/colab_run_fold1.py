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

    split_path = split_dir / "breakhis_binary_5fold.csv"
    run([
        sys.executable, "scripts/create_splits.py",
        "--manifest", str(dedup_dir / "breakhis_binary_deduplicated.csv"),
        "--output", str(split_path),
        "--n-splits", "5",
        "--seed", "42",
    ])

    # Report and enforce balance at the patient level. A patient with 200
    # images must count once, just like a patient with 40 images.
    import csv

    with split_path.open("r", newline="", encoding="utf-8-sig") as handle:
        split_rows = list(csv.DictReader(handle))
    all_test_patients = set()
    class_fold_counts = {0: [], 1: []}
    print("\nPatient-level outer-fold distribution:")
    for fold in range(1, 6):
        fold_test = [
            row for row in split_rows
            if row["fold"] == str(fold) and row["split"] == "test"
        ]
        patient_labels = {}
        for row in fold_test:
            patient = row["patient_id"]
            label = int(row["label"])
            previous = patient_labels.setdefault(patient, label)
            if previous != label:
                raise RuntimeError(f"Conflicting labels for patient {patient}.")
        overlap = all_test_patients.intersection(patient_labels)
        if overlap:
            raise RuntimeError(f"Patients repeated across test folds: {sorted(overlap)}")
        all_test_patients.update(patient_labels)
        counts = {
            label: sum(value == label for value in patient_labels.values())
            for label in (0, 1)
        }
        for label in (0, 1):
            class_fold_counts[label].append(counts[label])
        print(
            f"  Fold {fold}: {len(fold_test)} images, "
            f"{len(patient_labels)} patients, "
            f"{counts[0]} benign / {counts[1]} malignant patients"
        )

    if len(all_test_patients) != 81:
        raise RuntimeError(
            f"Expected 81 unique test patients across five folds; "
            f"found {len(all_test_patients)}."
        )
    for label, counts in class_fold_counts.items():
        if max(counts) - min(counts) > 1:
            raise RuntimeError(
                f"Patient-level class balance failed for label {label}: {counts}"
            )

    print("\nDataset audit, pixel deduplication, and patient-stratified five-fold generation passed.")


def run_tests() -> None:
    run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])


def train_fold_one(root: Path) -> Path:
    run_dir = (
        OUTPUTS / "experiments"
        / "resnet18_fold1_patient_class_balanced_seed42"
    )
    results_path = run_dir / "results.json"
    checkpoint_path = run_dir / "best_model.pt"
    required_artifacts = [
        checkpoint_path,
        results_path,
        run_dir / "inner_split_manifest.csv",
        run_dir / "validation_image_predictions.csv",
        run_dir / "validation_patient_predictions.csv",
        run_dir / "test_image_predictions.csv",
        run_dir / "test_patient_predictions.csv",
        run_dir / "history.csv",
    ]

    # Never reuse the earlier pilot checkpoint: it was trained on the old
    # image-stratified folds and has no patient-level split manifest.
    reuse_existing = False
    if all(path.is_file() for path in required_artifacts):
        existing_results = json.loads(results_path.read_text(encoding="utf-8"))
        reuse_existing = (
            existing_results.get("split_protocol")
            == "stratified_patient_level_outer_and_inner"
            and existing_results.get("fold") == 1
            and existing_results.get("sampling_strategy") == "patient_class_balanced"
            and existing_results.get("seed") == 42
            and existing_results.get("is_smoke_test") is False
        )

    if reuse_existing:
        print(
            "\nFound a completed run using patient-level outer and inner splits. "
            "Checking exact split membership before reuse.",
            flush=True,
        )
    else:
        if run_dir.exists():
            print(
                "\nRemoving stale/incomplete Fold 1 outputs. "
                "The old pilot must not be reused with the revised folds.",
                flush=True,
            )
            shutil.rmtree(run_dir)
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

    missing = [str(path) for path in required_artifacts if not path.is_file()]
    if missing:
        raise RuntimeError("Experiment artifacts are missing: " + ", ".join(missing))

    results = json.loads(results_path.read_text(encoding="utf-8"))
    if results.get("split_protocol") != "stratified_patient_level_outer_and_inner":
        raise RuntimeError("Experiment does not use the revised patient-level split protocol.")
    if results.get("is_smoke_test") is not False:
        raise RuntimeError("Unexpected smoke-test results; refusing to package.")
    if results.get("image_level_test_metrics") is None:
        raise RuntimeError("Full outer-test image metrics are missing.")
    if results.get("patient_level_test_metrics") is None:
        raise RuntimeError("Full outer-test patient metrics are missing.")

    import csv
    from medadapt.datasets.fold_data import (
        load_outer_fold_rows,
        split_training_validation,
    )

    split_path = OUTPUTS / "splits" / "breakhis_binary_5fold.csv"
    outer_train, expected_test_rows = load_outer_fold_rows(split_path, 1)
    expected_train_rows, expected_validation_rows = split_training_validation(
        outer_train, n_splits=5, validation_fold=0, random_state=42
    )

    expected_membership = {}
    for split_name, rows in (
        ("train", expected_train_rows),
        ("validation", expected_validation_rows),
        ("test", expected_test_rows),
    ):
        for row in rows:
            expected_membership[str(row["image_path"])] = (
                str(row["patient_id"]), int(row["label"]), split_name
            )

    with (run_dir / "inner_split_manifest.csv").open(
        "r", newline="", encoding="utf-8-sig"
    ) as handle:
        saved_membership_rows = list(csv.DictReader(handle))
    saved_membership = {
        str(row["image_path"]): (
            str(row["patient_id"]), int(row["label"]), str(row["split"])
        )
        for row in saved_membership_rows
    }
    if saved_membership != expected_membership:
        raise RuntimeError(
            "Saved train/validation/test membership does not match the "
            "current patient-stratified folds. Do not reuse this run."
        )

    expected_test_paths = set(row["image_path"] for row in expected_test_rows)
    with (run_dir / "test_image_predictions.csv").open(
        "r", newline="", encoding="utf-8-sig"
    ) as handle:
        test_image_predictions = list(csv.DictReader(handle))
    saved_test_paths = [row["image_path"] for row in test_image_predictions]
    if len(saved_test_paths) != len(set(saved_test_paths)):
        raise RuntimeError("Duplicate image paths in saved test predictions.")
    if set(saved_test_paths) != expected_test_paths:
        raise RuntimeError(
            "Saved test prediction paths do not exactly match the current Fold 1 test set."
        )
    for prediction in test_image_predictions:
        expected = expected_membership[prediction["image_path"]]
        if (
            prediction["patient_id"] != expected[0]
            or int(prediction["label"]) != expected[1]
            or expected[2] != "test"
        ):
            raise RuntimeError(
                f"Saved test prediction metadata mismatch: {prediction['image_path']}"
            )

    expected_test_patients = {
        str(row["patient_id"]): int(row["label"]) for row in expected_test_rows
    }
    with (run_dir / "test_patient_predictions.csv").open(
        "r", newline="", encoding="utf-8-sig"
    ) as handle:
        test_patient_predictions = list(csv.DictReader(handle))
    saved_patient_labels = {
        str(row["patient_id"]): int(row["label"])
        for row in test_patient_predictions
    }
    if saved_patient_labels != expected_test_patients:
        raise RuntimeError(
            "Saved patient predictions do not exactly match the current Fold 1 test patients."
        )

    image_metrics = results["image_level_test_metrics"]
    patient_metrics = results["patient_level_test_metrics"]
    expected_test_images = len(expected_test_rows)
    expected_test_patient_count = len(expected_test_patients)
    expected_test_classes = {
        str(label): sum(int(row["label"]) == label for row in expected_test_rows)
        for label in (0, 1)
    }
    if image_metrics.get("n_samples") != expected_test_images:
        raise RuntimeError(
            "Test image coverage does not match the current Fold 1 split: "
            f"expected {expected_test_images}, found {image_metrics.get('n_samples')}."
        )
    if patient_metrics.get("n_samples") != expected_test_patient_count:
        raise RuntimeError(
            "Test patient coverage does not match the current Fold 1 split: "
            f"expected {expected_test_patient_count}, found {patient_metrics.get('n_samples')}."
        )
    if image_metrics.get("n_benign") != expected_test_classes["0"]:
        raise RuntimeError("Benign image count does not match the Fold 1 split.")
    if image_metrics.get("n_malignant") != expected_test_classes["1"]:
        raise RuntimeError("Malignant image count does not match the Fold 1 split.")

    print(
        "Validated exact patient-level Fold 1 coverage:",
        f"{expected_test_images} images, {expected_test_patient_count} patients,",
        f"patient counts={results['inner_split']['test']}",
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
