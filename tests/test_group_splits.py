from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from medadapt.datasets.splits import generate_grouped_folds


def sample_rows():
    return [
        {"image_path": f"{label}-{patient}/{image}.png", "label": str(label),
         "patient_id": f"{label}-{patient}", "parse_status": "ok"}
        for label in (0, 1) for patient in range(10) for image in range(3)
    ]


class PatientGroupedSplitTests(unittest.TestCase):
    def test_patient_stratification_ignores_unequal_image_counts(self):
        rows = sample_rows()
        # One patient has many more images. It must still count as one patient
        # during fold assignment, not outweigh other patients in its class.
        rows.extend({
            "image_path": f"0-0/extra-{index}.png",
            "label": "0",
            "patient_id": "0-0",
            "parse_status": "ok",
        } for index in range(100))

        result = generate_grouped_folds(rows, n_splits=5, random_state=42)
        tested = []
        test_image_paths = set()

        for fold in range(1, 6):
            current = [row for row in result if row["fold"] == fold]
            train_patients = {
                row["patient_id"] for row in current if row["split"] == "train"
            }
            test_rows = [row for row in current if row["split"] == "test"]
            test_patients = {row["patient_id"] for row in test_rows}

            self.assertTrue(train_patients.isdisjoint(test_patients))
            patient_labels = {
                row["patient_id"]: int(row["label"]) for row in test_rows
            }
            class_counts = {
                label: sum(value == label for value in patient_labels.values())
                for label in (0, 1)
            }
            self.assertEqual(class_counts, {0: 2, 1: 2})
            tested.extend(test_patients)

            current_paths = {row["image_path"] for row in test_rows}
            self.assertTrue(test_image_paths.isdisjoint(current_paths))
            test_image_paths.update(current_paths)

        self.assertEqual(len(tested), 20)
        self.assertEqual(len(set(tested)), 20)
        self.assertEqual(len(test_image_paths), len(rows))

    def test_split_is_reproducible(self):
        rows = sample_rows()
        first = generate_grouped_folds(rows, n_splits=5, random_state=17)
        second = generate_grouped_folds(rows, n_splits=5, random_state=17)
        self.assertEqual(
            [(row["image_path"], row["fold"], row["split"]) for row in first],
            [(row["image_path"], row["fold"], row["split"]) for row in second],
        )

    def test_conflicting_patient_labels_are_rejected(self):
        rows = sample_rows()
        rows.append({"image_path": "x.png", "label": "1", "patient_id": "0-0", "parse_status": "ok"})
        with self.assertRaises(ValueError):
            generate_grouped_folds(rows)

    def test_invalid_metadata_is_rejected(self):
        rows = sample_rows()
        rows[0]["parse_status"] = "unparsed"
        with self.assertRaises(ValueError):
            generate_grouped_folds(rows)

    def test_duplicate_image_paths_are_rejected(self):
        rows = sample_rows()
        rows.append(dict(rows[0]))
        with self.assertRaisesRegex(ValueError, "Duplicate image_path"):
            generate_grouped_folds(rows)


if __name__ == "__main__":
    unittest.main()
