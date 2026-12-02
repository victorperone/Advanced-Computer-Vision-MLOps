import csv
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import keras
import numpy as np
import tensorflow as tf

from src.artifacts import append_experiment, publish_best_checkpoint
from src.data_loader import organize_validation_data
from src.deit import _resize_patch_kernel, _resize_positions
from src.ensemble import hard_vote, save_ensemble, soft_vote
from src.grad_cam import compute_attention_rollout
from src.linear_probe import fit_linear_probe
from src.models import get_model, load_checkpoint
from src.pipeline import load_validation, training_pipeline
from src.splits import create_development_split


class DataTests(unittest.TestCase):
    def test_development_split_matches_manifest_and_keeps_source_files(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("a", "b"):
                folder = root / "source" / name / "images"
                folder.mkdir(parents=True)
                for index in range(3):
                    (folder / f"{index}.JPEG").write_bytes(bytes([index]))
            split = root / "split"
            manifest = create_development_split(root / "source", split, per_class=1)
            self.assertEqual(create_development_split(root / "source", split, per_class=1), manifest)
            with manifest.open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 6)
            self.assertEqual(len({row["source"] for row in rows}), 6)
            self.assertEqual(sum(row["split"] == "dev" for row in rows), 2)
            for row in rows:
                path = root / "source" / row["source"]
                self.assertEqual((split / row["split"] / row["class"] / path.name).resolve(), path)

    def test_organizer_repairs_flat_and_notebook_layouts(self):
        with TemporaryDirectory() as temp:
            val = Path(temp)
            images = val / "images"
            images.mkdir()
            (val / "class_b").mkdir()
            (val / "val_annotations.txt").write_text("a.JPEG\tclass_a\nb.JPEG\tclass_b\n")
            (images / "a.JPEG").write_bytes(b"a")
            (val / "class_b" / "b.jpeg").write_bytes(b"b")

            self.assertEqual(organize_validation_data(images), 2)
            self.assertEqual((images / "class_a" / "a.JPEG").read_bytes(), b"a")
            self.assertEqual((images / "class_b" / "b.JPEG").read_bytes(), b"b")
            self.assertEqual(organize_validation_data(images), 0)

    def test_validation_rejects_mismatched_labels_before_decoding(self):
        with TemporaryDirectory() as temp:
            for name in ("a", "c"):
                (Path(temp) / name).mkdir()
            with self.assertRaisesRegex(ValueError, "class folders do not match"):
                load_validation({"val_dir": temp, "num_classes": 2}, ["a", "b"])

    def test_augmentation_outputs_float32_with_mixed_precision_enabled(self):
        original = keras.mixed_precision.global_policy()
        try:
            keras.mixed_precision.set_global_policy("mixed_float16")
            images = tf.fill((4, 16, 16, 3), 127.0)
            labels = tf.eye(4)
            dataset = tf.data.Dataset.from_tensors((images, labels))
            for architecture in ("resnet", "efficientnet"):
                augmented, mixed_labels = next(iter(training_pipeline(dataset, architecture, 16)))
                self.assertEqual(augmented.dtype, tf.float32)
                np.testing.assert_allclose(tf.reduce_sum(mixed_labels, axis=1), np.ones(4), atol=1e-6)
                self.assertTrue(np.isfinite(augmented).all())
        finally:
            keras.mixed_precision.set_global_policy(original)


class ArtifactTests(unittest.TestCase):
    def test_publish_prefers_earlier_phase_and_preserves_prior_file(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            published = directory / "efficientnet_finetuned_best.keras"
            earlier = directory / "efficientnet_p2a_best.keras"
            candidate = directory / "current_run.keras"
            for path, contents in [(published, b"previous"), (earlier, b"earlier"), (candidate, b"candidate")]:
                path.write_bytes(contents)
            scores = {published: 0.81, earlier: 0.82}
            with patch("src.artifacts._checkpoint_accuracy", side_effect=lambda path, _: scores[path]):
                _, score = publish_best_checkpoint(
                    published, None, candidate=(candidate, 0.80), legacy=(earlier,),
                )
            self.assertEqual(score, 0.82)
            self.assertEqual(published.read_bytes(), b"earlier")
            self.assertEqual(candidate.read_bytes(), b"candidate")
            archive, = (directory / "archive").glob("*.keras")
            self.assertEqual(archive.read_bytes(), b"previous")

    def test_missing_checkpoint_can_be_published(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "experiment_logs.csv").write_text("Model,Val_Accuracy\nRESNET,0.99\n")
            candidate = directory / "run.keras"
            candidate.write_bytes(b"current")
            published, score = publish_best_checkpoint(
                directory / "resnet_scratch_best.keras", None, candidate=(candidate, 0.12),
            )
            self.assertEqual(score, 0.12)
            self.assertEqual(published.read_bytes(), b"current")

    def test_refitting_preserves_a_published_checkpoint_alias(self):
        model = get_model(
            "vit", (8, 8, 3), 2, patch_size=4, projection_dim=8,
            num_heads=2, transformer_layers=1,
        )
        images = tf.stack((tf.zeros((8, 8, 3)), tf.fill((8, 8, 3), 255.0)))
        train = tf.data.Dataset.from_tensors((images, tf.eye(2)))
        cfg = {"model_type": "vit", "num_classes": 2, "pretrained": False}
        with TemporaryDirectory() as temp:
            output = Path(temp) / "probe.keras"
            published = Path(temp) / "published.keras"
            model.save(output)
            published.hardlink_to(output)
            previous = published.read_bytes()
            with patch("src.linear_probe.configure_runtime"), patch(
                "src.linear_probe.load_training_data", return_value=(train, None, [], []),
            ):
                fit_linear_probe(cfg, output, initialize=output, epochs=1, fixed_epochs=True)
            self.assertFalse(published.samefile(output))
            self.assertEqual(published.read_bytes(), previous)
            self.assertEqual(load_checkpoint(output).output_shape, (None, 2))

    def test_experiment_log_preserves_legacy_history_column(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            csv_file = directory / "experiment_logs.csv"
            csv_file.write_text("Model,Val_Accuracy\nRESNET,0.9,old_history.csv\n")
            cfg = {
                "logs_dir": temp, "models_dir": temp, "model_type": "resnet",
                "profile_name": "laptop", "batch_size": 4,
                "pretrained": False, "label_smoothing": 0.1, "seed": 42,
            }
            best = dict(loss=0.2, accuracy=0.9, val_loss=0.3, val_accuracy=0.8)
            append_experiment(
                cfg, "run", datetime.now(), "train", best, "new_history.csv",
                directory / "run.keras", directory / "best.keras",
                epochs=1, input_size=64, learning_rate=0.001, weight_decay=0.0001,
            )
            with csv_file.open() as file:
                old, new = list(csv.DictReader(file))
            self.assertEqual(old["History_File"], "old_history.csv")
            self.assertEqual(new["History_File"], "new_history.csv")
            self.assertEqual(new["Run_Checkpoint"], "run.keras")


class InferenceTests(unittest.TestCase):
    def test_deit_resize_preserves_patch_scale_and_class_position(self):
        kernel = np.arange(24, dtype=np.float32).reshape(2, 2, 3, 2)
        resized = _resize_patch_kernel(kernel, (1, 1))
        np.testing.assert_allclose(resized, kernel.sum(axis=(0, 1), keepdims=True))

        patch_position = np.array([3, -7], dtype=np.float32)
        positions = np.vstack(([8, 11], np.tile(patch_position, (4, 1)))).astype(np.float32)
        resized = _resize_positions(positions, (3, 3))
        np.testing.assert_array_equal(resized[0], positions[0])
        np.testing.assert_allclose(resized[1:], np.tile(patch_position, (9, 1)), atol=1e-6)

    def test_legacy_input_cast_can_load_without_executing_lambda(self):
        def legacy_cast(inputs):
            return tf.cast(inputs, tf.float32)

        legacy_cast.__module__ = "src.models"
        inputs = keras.Input((4,), dtype="float64")
        outputs = keras.layers.Lambda(legacy_cast, name="input_float32_cast")(inputs)
        model = keras.Model(inputs, outputs)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "legacy.keras"
            model.save(path)
            with patch("keras.src.utils.generic_utils.func_load", side_effect=AssertionError("Bytecode load")):
                restored = load_checkpoint(path)
            actual = restored(tf.constant([[1, 2, 3, 4]], dtype=tf.float64))
        self.assertEqual(actual.dtype, tf.float32)
        np.testing.assert_array_equal(actual, [[1, 2, 3, 4]])

    def test_vit_roundtrip_preserves_mixed_precision_and_rollout(self):
        original = keras.mixed_precision.global_policy()
        try:
            keras.mixed_precision.set_global_policy("mixed_float16")
            model = get_model(
                "vit", (16, 16, 3), 3, patch_size=8, projection_dim=8,
                num_heads=2, transformer_layers=2,
            )
            image = np.ones((16, 16, 3), dtype=np.float32)
            expected = model(image[None], training=False).numpy()
            with TemporaryDirectory() as temp:
                path = Path(temp) / "vit.keras"
                model.save(path)
                keras.mixed_precision.set_global_policy("float32")
                restored = load_checkpoint(path)
                np.testing.assert_allclose(restored(image[None], training=False), expected, atol=1e-6)
                heatmap, predicted, _ = compute_attention_rollout(restored, image)
                self.assertEqual(predicted, expected.argmax())
                self.assertEqual(heatmap.shape, (16, 16))
                self.assertTrue(np.isfinite(heatmap).all())
        finally:
            keras.mixed_precision.set_global_policy(original)

    def test_hard_voting_breaks_ties_among_voted_classes(self):
        probabilities = np.array([
            [[0.51, 0.00, 0.49], [0.80, 0.19, 0.01]],
            [[0.00, 0.52, 0.48], [0.70, 0.25, 0.05]],
        ])
        np.testing.assert_array_equal(hard_vote(probabilities), [1, 0])
        np.testing.assert_array_equal(soft_vote(probabilities), [2, 0])

    def test_ensemble_reports_record_voted_predictions(self):
        probabilities = np.array([
            [[0.51, 0.00, 0.49], [0.80, 0.19, 0.01]],
            [[0.00, 0.52, 0.48], [0.70, 0.25, 0.05]],
        ], dtype=np.float32)
        targets = np.array([2, 0])
        members = {Path("a.keras"): 0.5, Path("b.keras"): 0.5}
        with TemporaryDirectory() as temp:
            for method, expected, accuracy in (("soft", [2, 0], 1.0), ("hard", [1, 0], 0.5)):
                output = Path(temp) / method
                result = save_ensemble(output, probabilities, targets, ["x", "y", "z"], ["i.JPEG", "j.JPEG"],
                                       method=method, use_tta=True, members=members)
                self.assertEqual(result["accuracy"], accuracy)
                with (output / "evaluation" / "ensemble" / "predictions.csv").open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual([int(row["predicted_label_index"]) for row in rows], expected)
                self.assertEqual(list(rows[0]), ["image_path", "true_label_index", "predicted_label_index",
                                                 "confidence", "true_label", "predicted_label"])
                summary = json.loads((output / "ensemble.json").read_text())
                self.assertEqual((summary["method"], summary["tta"], summary["accuracy"]), (method, True, accuracy))
                self.assertEqual([member["path"] for member in summary["members"]], ["a.keras", "b.keras"])


if __name__ == "__main__":
    unittest.main()
