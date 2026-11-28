"""Patient-level stratified cross-validation split generation for BreakHis."""
from __future__ import annotations

from typing import Any, Iterable

from sklearn.model_selection import StratifiedKFold


def stratified_patient_partitions(
    patient_labels: dict[str, int],
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[set[str], set[str]]]:
    """Split unique patients, not images, while stratifying by patient label.

    Returns (train_patient_ids, held_out_patient_ids) for each fold. This
    guarantees that class balance is optimized over patients, so patients
    with many images do not dominate the fold assignment.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    normalized = {str(patient): int(label) for patient, label in patient_labels.items()}
    patients = sorted(normalized)
    if not patients:
        raise ValueError("No patients were provided for stratification.")

    labels = [normalized[patient] for patient in patients]
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Patient labels must be binary (0 or 1).")

    class_patient_counts = {
        label: sum(value == label for value in labels)
        for label in (0, 1)
    }
    if min(class_patient_counts.values()) < n_splits:
        raise ValueError(
            f"Cannot create {n_splits} patient-stratified folds: "
            f"patient counts by class are {class_patient_counts}. Each class "
            "needs at least n_splits patients."
        )

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    partitions: list[tuple[set[str], set[str]]] = []
    tested: set[str] = set()

    for train_indices, held_out_indices in splitter.split(patients, labels):
        train_patients = {patients[int(index)] for index in train_indices}
        held_out_patients = {patients[int(index)] for index in held_out_indices}

        if not train_patients.isdisjoint(held_out_patients):
            raise RuntimeError("Patient leakage detected during patient stratification.")
        overlap = tested.intersection(held_out_patients)
        if overlap:
            raise RuntimeError(
                "Patients assigned to multiple held-out folds: "
                + ", ".join(sorted(overlap))
            )
        tested.update(held_out_patients)
        partitions.append((train_patients, held_out_patients))

    if tested != set(patients):
        missing = set(patients).difference(tested)
        raise RuntimeError(
            "Some patients were not assigned to a held-out fold: "
            + ", ".join(sorted(missing))
        )

    return partitions


def generate_grouped_folds(
    rows: Iterable[dict[str, Any]],
    n_splits: int = 5,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Assign every image to patient-disjoint, patient-stratified folds.

    Required columns: image_path, label, patient_id and parse_status.
    Each patient must have exactly one binary label. Every patient appears
    in the test set of exactly one fold. Stratification is performed on one
    record per patient, not on the full image manifest.
    """
    records = [dict(row) for row in rows]
    if not records:
        raise ValueError("The manifest contains no image records.")

    required = {"image_path", "label", "patient_id", "parse_status"}
    missing_columns = required.difference(records[0])
    if missing_columns:
        raise ValueError(
            "Manifest is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    invalid = [
        row for row in records
        if row.get("parse_status") != "ok"
        or not str(row.get("patient_id", "")).strip()
        or str(row.get("label", "")).strip() not in {"0", "1"}
    ]
    if invalid:
        raise ValueError(
            f"{len(invalid)} manifest rows have missing or invalid patient "
            "metadata. Resolve the audit errors before generating folds."
        )

    records.sort(
        key=lambda row: (
            str(row["patient_id"]),
            str(row["image_path"]),
        )
    )

    patient_labels: dict[str, int] = {}
    seen_image_paths: set[str] = set()
    for row in records:
        image_path = str(row["image_path"])
        if image_path in seen_image_paths:
            raise ValueError(f"Duplicate image_path in manifest: {image_path!r}")
        seen_image_paths.add(image_path)

        patient_id = str(row["patient_id"])
        label = int(row["label"])
        previous = patient_labels.setdefault(patient_id, label)
        if previous != label:
            raise ValueError(
                f"Patient {patient_id!r} has conflicting binary labels "
                f"({previous} and {label}). Check filename parsing and IDs."
            )

    patient_partitions = stratified_patient_partitions(
        patient_labels, n_splits=n_splits, random_state=random_state
    )

    output: list[dict[str, Any]] = []
    test_patients_seen: list[set[str]] = []

    for fold_number, (train_patients, test_patients) in enumerate(
        patient_partitions, start=1
    ):
        if train_patients.intersection(test_patients):
            raise RuntimeError(f"Patient leakage detected in fold {fold_number}.")

        test_patients_seen.append(test_patients)
        for row in records:
            patient_id = str(row["patient_id"])
            split_name = "train" if patient_id in train_patients else "test"
            output.append({**row, "fold": fold_number, "split": split_name})

    seen: set[str] = set()
    for fold_patients in test_patients_seen:
        overlap = seen.intersection(fold_patients)
        if overlap:
            raise RuntimeError(
                "Some patients occur in the test set of multiple folds: "
                + ", ".join(sorted(overlap))
            )
        seen.update(fold_patients)

    if seen != set(patient_labels):
        missing = set(patient_labels).difference(seen)
        raise RuntimeError(
            "Some patients were not assigned to a test fold: "
            + ", ".join(sorted(missing))
        )

    return output
