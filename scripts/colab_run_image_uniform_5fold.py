"""Run corrected patient-stratified outer image-uniform five-fold baseline on a Colab CUDA runtime.

Completed folds are reused only when their saved train/validation/test
membership exactly matches the current patient-level split manifest.
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = Path("/content")
OUTPUTS = REPO_ROOT / "outputs"
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from colab_run_fold1 import (  # noqa: E402
    ensure_runtime,
    download_and_extract,
    prepare_data,
    run_tests,
)


def run(command: list[str]) -> None:
    print("\n$", " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_partition(rows: list[dict]) -> dict[str, int]:
    patient_labels: dict[str, int] = {}
    for row in rows:
        patient = str(row["patient_id"])
        label = int(row["label"])
        previous = patient_labels.setdefault(patient, label)
        if previous != label:
            raise ValueError(f"Patient {patient!r} has conflicting labels.")
    return {
        "images": len(rows),
        "patients": len(patient_labels),
        "benign_images": sum(int(row["label"]) == 0 for row in rows),
        "malignant_images": sum(int(row["label"]) == 1 for row in rows),
        "benign_patients": sum(label == 0 for label in patient_labels.values()),
        "malignant_patients": sum(label == 1 for label in patient_labels.values()),
    }


def validate_outer_folds(split_path: Path) -> list[dict]:
    rows = read_csv(split_path)
    if len(rows) != 5 * 7784:
        raise RuntimeError(f"Expected 38,920 fold rows; found {len(rows)}.")

    all_test_patients: set[str] = set()
    all_paths = {row["image_path"] for row in rows}
    if len(all_paths) != 7784:
        raise RuntimeError(f"Expected 7,784 unique images; found {len(all_paths)}.")

    summaries = []
    for fold in range(1, 6):
        selected = [row for row in rows if int(row["fold"]) == fold]
        train = [row for row in selected if row["split"] == "train"]
        test = [row for row in selected if row["split"] == "test"]
        if len(train) + len(test) != 7784:
            raise RuntimeError(f"Fold {fold} does not cover all 7,784 images.")

        train_patients = {row["patient_id"] for row in train}
        test_patient_labels: dict[str, int] = {}
        for row in test:
            patient = str(row["patient_id"])
            label = int(row["label"])
            previous = test_patient_labels.setdefault(patient, label)
            if previous != label:
                raise RuntimeError(f"Conflicting test labels for patient {patient}.")

        test_patients = set(test_patient_labels)
        if not train_patients.isdisjoint(test_patients):
            raise RuntimeError(f"Patient leakage in outer fold {fold}.")
        overlap = all_test_patients.intersection(test_patients)
        if overlap:
            raise RuntimeError(
                f"Patients repeated across held-out folds: {sorted(overlap)}"
            )
        all_test_patients.update(test_patients)

        counts = {
            label: sum(value == label for value in test_patient_labels.values())
            for label in (0, 1)
        }
        summaries.append({
            "fold": fold,
            "test_images": len(test),
            "test_patients": len(test_patients),
            "benign_patients": counts[0],
            "malignant_patients": counts[1],
            "benign_images": sum(int(row["label"]) == 0 for row in test),
            "malignant_images": sum(int(row["label"]) == 1 for row in test),
        })

    if len(all_test_patients) != 81:
        raise RuntimeError(
            f"Expected 81 unique test patients across folds; found {len(all_test_patients)}."
        )
    for label in (0, 1):
        values = [row["benign_patients"] if label == 0 else row["malignant_patients"]
                  for row in summaries]
        if max(values) - min(values) > 1:
            raise RuntimeError(
                f"Patient-level class distribution is not balanced for label {label}: {values}"
            )

    print("\nPatient-level outer-fold distribution:")
    for row in summaries:
        print(
            f"  Fold {row['fold']}: {row['test_images']} images, "
            f"{row['test_patients']} patients, "
            f"{row['benign_patients']} benign / "
            f"{row['malignant_patients']} malignant"
        )
    return summaries


def expected_membership_for_fold(fold: int, split_path: Path):
    from medadapt.datasets.fold_data import (
        load_outer_fold_rows,
        split_training_validation,
    )

    outer_train, expected_test = load_outer_fold_rows(split_path, fold)
    expected_train, expected_validation = split_training_validation(
        outer_train, n_splits=5, validation_fold=0, random_state=42
    )

    membership: dict[str, tuple[str, int, str]] = {}
    expected_rows = {
        "train": expected_train,
        "validation": expected_validation,
        "test": expected_test,
    }
    for split_name, partition in expected_rows.items():
        for row in partition:
            image_path = str(row["image_path"])
            if image_path in membership:
                raise RuntimeError(f"Duplicate path across partitions: {image_path}")
            membership[image_path] = (
                str(row["patient_id"]), int(row["label"]), split_name
            )
    return expected_rows, membership


def validate_prediction_file(
    path: Path,
    expected_rows: list[dict],
    expected_membership: dict[str, tuple[str, int, str]],
    split_name: str,
) -> None:
    predictions = read_csv(path)
    paths = [row["image_path"] for row in predictions]
    expected_paths = {str(row["image_path"]) for row in expected_rows}
    if len(paths) != len(set(paths)) or set(paths) != expected_paths:
        raise RuntimeError(
            f"{split_name} image predictions do not exactly cover their split."
        )
    for row in predictions:
        patient, label, expected_split = expected_membership[row["image_path"]]
        if (
            row["patient_id"] != patient
            or int(row["label"]) != label
            or expected_split != split_name
        ):
            raise RuntimeError(
                f"{split_name} prediction metadata mismatch: {row['image_path']}"
            )


def validate_patient_predictions(
    path: Path,
    expected_rows: list[dict],
    split_name: str,
) -> None:
    predictions = read_csv(path)
    expected: dict[str, tuple[int, int]] = {}
    for row in expected_rows:
        patient = str(row["patient_id"])
        label = int(row["label"])
        previous = expected.setdefault(patient, (label, 0))
        if previous[0] != label:
            raise RuntimeError(f"Conflicting labels for patient {patient}.")
        expected[patient] = (label, previous[1] + 1)

    observed: dict[str, tuple[int, int]] = {}
    for row in predictions:
        patient = str(row["patient_id"])
        if patient in observed:
            raise RuntimeError(f"Duplicate patient prediction: {patient}")
        observed[patient] = (int(row["label"]), int(row["image_count"]))

    if observed != expected:
        raise RuntimeError(
            f"{split_name} patient predictions do not match exact expected patients/images."
        )


def train_or_reuse_fold(fold: int, root: Path, split_path: Path) -> Path:
    run_dir = (
        OUTPUTS / "experiments"
        / f"resnet18_fold{fold}_image_uniform_seed42"
    )
    required = [
        run_dir / "best_model.pt",
        run_dir / "results.json",
        run_dir / "history.csv",
        run_dir / "inner_split_manifest.csv",
        run_dir / "validation_image_predictions.csv",
        run_dir / "validation_patient_predictions.csv",
        run_dir / "test_image_predictions.csv",
        run_dir / "test_patient_predictions.csv",
    ]

    reusable = False
    if all(path.is_file() for path in required):
        saved = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        reusable = (
            saved.get("split_protocol") == "stratified_patient_level_outer_and_inner"
            and saved.get("fold") == fold
            and saved.get("sampling_strategy") == "image_uniform"
            and saved.get("seed") == 42
            and saved.get("is_smoke_test") is False
        )

    if reusable:
        print(
            f"\nFold {fold}: found a completed patient-stratified run; "
            "validating exact split membership before reuse.",
            flush=True,
        )
    else:
        if run_dir.exists():
            print(f"\nFold {fold}: removing stale/incomplete outputs.", flush=True)
            shutil.rmtree(run_dir)
        run([
            sys.executable, "scripts/train_resnet18.py",
            "--root", str(root),
            "--fold-csv", str(split_path),
            "--fold", str(fold),
            "--sampling", "image_uniform",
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

    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Fold {fold} is missing artifacts: {missing}")

    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    if results.get("split_protocol") != "stratified_patient_level_outer_and_inner":
        raise RuntimeError(f"Fold {fold} did not use patient-level stratification.")
    if results.get("is_smoke_test") is not False:
        raise RuntimeError(f"Fold {fold} is a smoke test, not a full experiment.")

    expected_rows, membership = expected_membership_for_fold(fold, split_path)
    expected_manifest = {
        path: identity
        for path, identity in membership.items()
    }
    saved_manifest_rows = read_csv(run_dir / "inner_split_manifest.csv")
    saved_manifest = {
        str(row["image_path"]): (
            str(row["patient_id"]), int(row["label"]), str(row["split"])
        )
        for row in saved_manifest_rows
    }
    if saved_manifest != expected_manifest:
        raise RuntimeError(
            f"Fold {fold} saved membership differs from the current split. "
            "Refusing to reuse/package."
        )

    validate_prediction_file(
        run_dir / "validation_image_predictions.csv",
        expected_rows["validation"], membership, "validation"
    )
    validate_prediction_file(
        run_dir / "test_image_predictions.csv",
        expected_rows["test"], membership, "test"
    )
    validate_patient_predictions(
        run_dir / "validation_patient_predictions.csv",
        expected_rows["validation"], "validation"
    )
    validate_patient_predictions(
        run_dir / "test_patient_predictions.csv",
        expected_rows["test"], "test"
    )

    image_metrics = results.get("image_level_test_metrics") or {}
    patient_metrics = results.get("patient_level_test_metrics") or {}
    expected_test_summary = summarize_partition(expected_rows["test"])
    if image_metrics.get("n_samples") != expected_test_summary["images"]:
        raise RuntimeError(f"Fold {fold} image-level test coverage mismatch.")
    if patient_metrics.get("n_samples") != expected_test_summary["patients"]:
        raise RuntimeError(f"Fold {fold} patient-level test coverage mismatch.")
    if (
        image_metrics.get("n_benign") != expected_test_summary["benign_images"]
        or image_metrics.get("n_malignant") != expected_test_summary["malignant_images"]
    ):
        raise RuntimeError(f"Fold {fold} test image class counts mismatch.")

    results["validated_test_partition"] = expected_test_summary
    (run_dir / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(
        f"Fold {fold} validated: {expected_test_summary['images']} images, "
        f"{expected_test_summary['patients']} patients, "
        f"{expected_test_summary['benign_patients']} benign / "
        f"{expected_test_summary['malignant_patients']} malignant patients.",
        flush=True,
    )
    return run_dir


def package_results(run_dirs: list[Path], fold_summary: list[dict]) -> tuple[Path, Path]:
    summary_path = OUTPUTS / "splits" / "patient_fold_summary.csv"
    write_csv(summary_path, fold_summary)

    metadata_paths = [
        OUTPUTS / "dataset_audit" / "summary.json",
        OUTPUTS / "dataset_audit" / "pixel_duplicate_summary.json",
        OUTPUTS / "deduplicated" / "deduplication_summary.json",
        OUTPUTS / "splits" / "breakhis_binary_5fold.csv",
        summary_path,
    ]
    full_path = WORK_ROOT / "medadapt_image_uniform_5fold_full.zip"
    analysis_path = WORK_ROOT / "medadapt_image_uniform_5fold_analysis.zip"

    # Keep the full archive, including checkpoints, in Colab. Download the
    # smaller analysis archive by default; it has all data needed for
    # independent metrics, confidence intervals, and error analysis.
    with zipfile.ZipFile(
        full_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as full_archive, zipfile.ZipFile(
        analysis_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as analysis_archive:
        for run_dir in run_dirs:
            for path in run_dir.rglob("*"):
                if not path.is_file():
                    continue
                relative = path.relative_to(REPO_ROOT)
                full_archive.write(path, relative)
                if path.suffix.lower() != ".pt":
                    analysis_archive.write(path, relative)

        for path in metadata_paths:
            if path.is_file():
                relative = path.relative_to(REPO_ROOT)
                full_archive.write(path, relative)
                analysis_archive.write(path, relative)

    print("\n=== IMAGE-UNIFORM FIVE-FOLD BASELINE COMPLETE ===")
    print("Full archive (includes model checkpoints):", full_path)
    print("Full archive size (MB):", round(full_path.stat().st_size / 1024**2, 2))
    print("Analysis archive (no checkpoints):", analysis_path)
    print("Analysis archive size (MB):", round(analysis_path.stat().st_size / 1024**2, 2))
    print("Original BreakHis images are not included.")
    return full_path, analysis_path


def main() -> None:
    ensure_runtime()
    print("\n=== 1/5 DOWNLOAD AND EXTRACT ===")
    root = download_and_extract()
    print("\n=== 2/5 AUDIT, DEDUPLICATE, AND GENERATE PATIENT FOLDS ===")
    prepare_data(root)
    split_path = OUTPUTS / "splits" / "breakhis_binary_5fold.csv"
    fold_summary = validate_outer_folds(split_path)
    print("\n=== 3/5 RUN UNIT TESTS ===")
    run_tests()
    print("\n=== 4/5 TRAIN AND EVALUATE IMAGE-UNIFORM FIVE-FOLD BASELINE ===")
    run_dirs = []
    for fold in range(1, 6):
        print(f"\n===== OUTER FOLD {fold}/5 =====", flush=True)
        run_dirs.append(train_or_reuse_fold(fold, root, split_path))
    print("\n=== 5/5 PACKAGE RESULTS ===")
    full_zip, analysis_zip = package_results(run_dirs, fold_summary)
    print('Download this smaller file for analysis:', analysis_zip)


if __name__ == "__main__":
    main()
