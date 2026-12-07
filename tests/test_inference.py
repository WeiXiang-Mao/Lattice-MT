import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import numpy as np
from huggingface_hub.utils import EntryNotFoundError
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from lattice_mt import LatticeMT, resolve_recipe
from lattice_mt._sklearn.lattice_preprocessing.catalog import load_checkpoint_path
from lattice_mt._sklearn.multi_output import _class_views


class RecipeTest(unittest.TestCase):
    def test_all_group_recipes_use_the_published_checkpoint(self):
        checkpoint = resolve_recipe()["checkpoint"]
        self.assertEqual(Path(checkpoint["path"]).name, "lattice-mt.pt")
        for size in (1, 2, 4, 8, "all"):
            with self.subTest(size=size):
                recipe = resolve_recipe(size)
                self.assertEqual(recipe["model"], "lattice-mt")
                self.assertEqual(recipe["checkpoint"], checkpoint)
                self.assertEqual(recipe["max_targets_per_group"], None if size == "all" else size)

    def test_recipes_are_independent(self):
        recipe = resolve_recipe()
        recipe["common"].clear()
        recipe["checkpoint"].clear()
        fresh = resolve_recipe()
        self.assertEqual(fresh["common"]["ensemble_members"], 8)
        self.assertIn("sha256", fresh["checkpoint"])

    def test_invalid_group_size(self):
        for size in (True, 0, 3, "8", 8.0):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "group_size"):
                resolve_recipe(size)


class CheckpointTest(unittest.TestCase):
    def test_local_and_hub_paths_are_verified(self):
        payload = b"checkpoint test fixture"
        digest = hashlib.sha256(payload).hexdigest()
        recipe = {
            "model": "test",
            "checkpoint": {"path": "weights/model.pt", "sha256": digest},
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            path.write_bytes(payload)
            manifest_path = path.with_name("config.json")
            manifest_path.write_text(json.dumps({
                "model": "test",
                "checkpoint": {"filename": path.name, "sha256": digest},
            }), encoding="utf-8")
            self.assertEqual(load_checkpoint_path(recipe, model_path=path), path)
            with patch("huggingface_hub.hf_hub_download", side_effect=[manifest_path, path]) as download:
                self.assertEqual(load_checkpoint_path(recipe), path)
                self.assertEqual(download.call_args_list, [
                    call(repo_id="hachure-ai/Lattice-MT", filename="config.json", revision="main"),
                    call(repo_id="hachure-ai/Lattice-MT", filename="model.pt", revision="main"),
                ])
            with patch("huggingface_hub.hf_hub_download", side_effect=[EntryNotFoundError("Missing manifest"), path]) as download:
                resolved = load_checkpoint_path(recipe, repo_id="example/weights", revision="v1")
                self.assertEqual(resolved, path)
                self.assertEqual(download.call_args_list, [
                    call(repo_id="example/weights", filename="config.json", revision="v1"),
                    call(repo_id="example/weights", filename="model.pt", revision="v1"),
                ])
            path.write_bytes(b"wrong checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_checkpoint_path(recipe, model_path=path)
            with self.assertRaisesRegex(ValueError, "both repo_id and revision"):
                load_checkpoint_path(recipe, repo_id="example/weights")

    def test_mismatched_hub_manifest_is_rejected_before_downloading_weights(self):
        with TemporaryDirectory() as folder:
            manifest_path = Path(folder) / "config.json"
            manifest_path.write_text(json.dumps({
                "checkpoint": {"filename": "lattice-mt.pt", "sha256": "0" * 64},
            }), encoding="utf-8")
            with patch("huggingface_hub.hf_hub_download", return_value=manifest_path) as download:
                with self.assertRaisesRegex(ValueError, "does not match the expected checkpoint"):
                    load_checkpoint_path(resolve_recipe())
                download.assert_called_once_with(
                    repo_id="hachure-ai/Lattice-MT", filename="config.json", revision="main"
                )


class InferenceTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("LATTICE_MT_TEST_CHECKPOINT"), "Requires the Lattice-MT checkpoint")
    def test_query_chunk_size_override_is_per_call(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(20, 2))
        query = rng.normal(size=(257, 2))
        model = LatticeMT(
            target_types=["regression"],
            model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"],
            device="cpu",
        ).fit(X, X[:, :1])
        for invalid in (0, -1, True, 2.5):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "query_chunk_size"):
                model.predict(query, query_chunk_size=invalid)

        network = model._support_.model_
        forward = network.forward_with_cache
        chunk_rows = []

        def record_forward(**kwargs):
            if "X_test" in kwargs:
                chunk_rows.append(kwargs["X_test"].shape[1])
            return forward(**kwargs)

        with patch.object(network, "forward_with_cache", side_effect=record_forward):
            limited = model.predict(query, query_chunk_size=256)
            members = resolve_recipe()["common"]["ensemble_members"]
            self.assertEqual(chunk_rows, [256, 1] * members)
            chunk_rows.clear()
            default = model.predict_multi_target(query).prediction
            self.assertEqual(chunk_rows, [257] * members)
        np.testing.assert_allclose(limited.astype(float), default.astype(float), atol=1e-5, rtol=1e-5)

    def test_estimator_can_be_cloned_before_fit(self):
        original = LatticeMT(target_types=["classification", "regression"], group_size=4)
        model = clone(original)
        self.assertEqual(model.get_params(), original.get_params())
        with self.assertRaises(NotFittedError):
            model.predict(np.ones((2, 2)))

    def test_shift_preserves_alignment_and_single_class(self):
        support = SimpleNamespace(
            Y_support_=np.array([[2, 0], [0, 0], [1, 0]], dtype=np.float32),
            target_types_=np.array([1, 1]),
            target_num_classes_=np.array([3, 1]),
        )
        labels, maps = _class_views(support, 8)
        for member in range(8):
            np.testing.assert_array_equal(maps[member][0][[2, 0, 1]], labels[member][:, 0])
            np.testing.assert_array_equal(labels[member][:, 1], np.zeros(3))
        self.assertEqual(len({tuple(permutation[0]) for permutation in maps[:3]}), 3)

    @unittest.skipUnless(os.environ.get("LATTICE_MT_TEST_CHECKPOINT"), "Requires the Lattice-MT checkpoint")
    def test_mixed_prediction_and_group_override(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(23, 5))
        Y = np.empty((20, 3), dtype=object)
        Y[:, 0] = np.where(X[:20, 0] > 0, "high", "low")
        Y[:, 1] = X[:20, 1] + X[:20, 2]
        Y[:, 2] = 4.0
        model = LatticeMT(
            target_types=["classification", "regression", "regression"],
            model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"],
            device="cpu",
        ).fit(X[:20], Y)
        for group_size, recipe_group in ((1, "g1"), ("all", "gall"), (None, "g8")):
            with self.subTest(group_size=group_size):
                result = model.predict_multi_target(X[20:], group_size=group_size)
                self.assertEqual(result.metadata["group"], recipe_group)
                self.assertEqual(result.prediction.shape, (3, 3))
                cls, reg, constant = result.target_matrices
                np.testing.assert_allclose(cls.values.sum(axis=1), 1, atol=1e-5)
                np.testing.assert_array_equal(np.asarray(cls.classes)[cls.values.argmax(1)], result.prediction[:, 0])
                self.assertTrue(np.isfinite(reg.values).all())
                np.testing.assert_array_equal(constant.values, np.full((3, 1), 4.0))


if __name__ == "__main__":
    unittest.main()
