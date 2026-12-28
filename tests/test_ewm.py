"""Small CPU checks. No datasets, downloads or trained weights are required."""

import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ewm import mooccubex, qatd, talkmoves
from ewm.core import LocalEducationWorld, UnsupportedQuery, WorldAction, evolution_loss
from ewm.prepare import SOURCES, backbone, raw_file
from ewm.report import aggregate, formatted, read_records, report
from ewm.talk_data import indicator_features, with_history
from ewm.utils import check_split_sizes

ROOT = Path(__file__).resolve().parents[1]


class WorldTests(unittest.TestCase):
    def test_missing_observations_and_invalid_action(self):
        model = LocalEducationWorld(
            ("C:reply",), 2, 3, supported_actions=(WorldAction.UNKNOWN,)
        )
        initial = model.initial(n=2)
        missing = torch.full((2, 1), math.nan)
        after = model.observe(initial, missing)
        torch.testing.assert_close(after.mean, initial.mean)
        torch.testing.assert_close(after.memory, initial.memory)
        with self.assertRaises(UnsupportedQuery):
            model.advance(after, WorldAction.VISIT_RESOURCE, torch.ones(2, 3))
        step = model.advance(after, WorldAction.UNKNOWN, torch.ones(2, 3))
        loss, info = evolution_loss(
            step, missing, missing, torch.zeros_like(missing, dtype=torch.bool)
        )
        self.assertEqual(float(loss.detach()), 0.0)
        self.assertEqual(int(info["change_coordinates"]), 0)

    def test_qatd_render_excludes_labels_and_future(self):
        row = dict(
            context="lesson",
            history="earlier",
            latest_student="why?",
            recent_tutor="hint",
            target="future tutor",
            next_student_text="future reply",
        )
        for kind in ("all", "questions"):
            prompt = qatd.render(row, kind)
            self.assertIn("why?", prompt)
            self.assertNotIn("future", prompt)
        before, after, mask = qatd.annotations([row, {**row, "next_student_text": ""}])
        self.assertTrue(mask[0].all())
        self.assertFalse(mask[1].any())
        self.assertEqual(before.shape, after.shape)
        with self.assertRaises(ValueError):
            qatd.generation_metrics(["a"], [])

    def test_rank_mask_and_tie_rule(self):
        scores = torch.tensor([[99.0, 1.0, 1.0, 5.0, 0.0], [50.0, 2.0, 5.0, 5.0, 0.0]])
        ranks = mooccubex.rank_targets(scores, torch.tensor([2, 2]), torch.tensor([3, 1]))
        self.assertEqual(ranks.tolist(), [2, 1])
        with self.assertRaises(ValueError):
            mooccubex.rank_targets(scores, torch.tensor([2, 2]), torch.tensor([2, 1]))

    def test_cutoffs(self):
        m = mooccubex.metrics([1, 10, 11, 20, 21])
        self.assertAlmostEqual(m["recall@10"], 2 / 5)
        self.assertAlmostEqual(m["recall@20"], 4 / 5)
        self.assertAlmostEqual(m["mrr@20"], (1 + 1 / 10 + 1 / 11 + 1 / 20) / 5)
        self.assertAlmostEqual(m["ndcg@10"], (1 + 1 / math.log2(11)) / 5)
        with self.assertRaises(ValueError):
            mooccubex.metrics([0, 2])

    def test_backward_and_memory_readout(self):
        torch.manual_seed(17)
        x = torch.tensor([[0, 1, 2, 1, 2], [0, 1, 3, 2, 1]])
        y = torch.tensor([[1, 2, 1, 2, 3], [1, 3, 2, 1, 3]])
        f = torch.rand(2, 5, 7)
        f[:, :, 5:] = 1
        f[:, 0, 6] = 0
        model = mooccubex.WorldRecommender(4)
        loss = mooccubex.training_loss(model, x, f, y)
        loss.backward()
        self.assertTrue(torch.isfinite(model.world.core.delta_head.weight.grad).all())
        data = dict(
            train_x=x.numpy(),
            train_f=f.numpy(),
            train_y=y.numpy(),
            test_x=x.numpy(),
            test_f=f.numpy(),
            test_y=np.array([3, 3]),
        )
        ranks = mooccubex.extended_ranks(model, data, torch.device("cpu"))
        self.assertTrue(np.all((ranks >= 1) & (ranks <= 3)))

    def test_history_and_exposure_are_separate(self):
        row = dict(
            context="last",
            exposure="last",
            student="I have 2?",
            past=[("T", "first"), ("S", "second"), ("T", "last")],
        )
        history = with_history([row], 2)[0]
        self.assertEqual(history["context"], "Student: second Teacher: last")
        self.assertEqual(history["exposure"], "last")
        self.assertEqual(row["context"], "last")
        self.assertEqual(indicator_features([history]).shape, (1, 10))

    def test_short_long_and_empty_replies(self):
        y = np.array([0, 1, 2, 3, 4])
        m = talkmoves.metrics(y, y, np.array([0, 1, 3, 4, 8]))
        self.assertEqual(m["accuracy"], 1)
        self.assertEqual(m["macro_f1"], 1)
        self.assertEqual(m["short"], 0.4)
        self.assertEqual(m["long"], 0.4)
        scores = {name: np.eye(5) * 10 for name in talkmoves.ARCHITECTURES}
        p = talkmoves.pool(scores, np.arange(5), np.ones(5) / 5)
        np.testing.assert_array_equal(p, y)

    def test_split_sizes(self):
        with self.assertRaises(ValueError):
            check_split_sizes("all", {"train": []})
        with patch("ewm.utils.SPLITS", {"sample": {"counts": {"train": 2}}}):
            check_split_sizes("sample", {"train": [{"id": "b"}, {"id": "a"}]})

    def test_cohort_selection(self):
        selected = [i for i in range(100) if mooccubex._cohort(f"demo-{i}")]
        self.assertEqual(selected, [47, 81, 89, 98])

    def test_offline_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                raw_file(root, SOURCES["qatd"], offline=True)
            (root / "raw").mkdir()
            (root / "raw/qatd.zip").write_bytes(b"local data")
            raw_file(root, SOURCES["qatd"], offline=True)
            with self.assertRaises(FileNotFoundError):
                backbone(root, "t5-small", offline=True)
            dest = root / "models/t5-small"
            dest.mkdir(parents=True)
            for name in SOURCES["t5-small"]["files"]:
                (dest / name).write_bytes(b"local model file")
            backbone(root, "t5-small", offline=True)

    def test_model_download_uses_pinned_files(self):
        source = SOURCES["distilbert"]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("huggingface_hub.hf_hub_download") as fetch,
        ):
            root = Path(tmp)
            backbone(root, "distilbert", offline=False)
            fetched = [c.kwargs["filename"] for c in fetch.call_args_list]
            self.assertEqual(fetched, source["files"])
            for call in fetch.call_args_list:
                self.assertEqual(call.kwargs["revision"], source["revision"])
                self.assertEqual(call.kwargs["repo_id"], source["repo"])

    def test_raw_download_reuses_local_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "fixture.txt"
            original.write_bytes(b"example")
            source = {"file": "data.txt", "url": original.as_uri()}
            raw_file(root, source, offline=False)
            original.unlink()
            raw_file(root, source, offline=False)
            self.assertEqual((root / "raw/data.txt").read_bytes(), b"example")


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(read_records(ROOT / "results/seeds.csv"))

    def test_sample_sd(self):
        for row in self.rows:
            if row["task"] == "all" and row["metric"] == "bleu":
                row["value"] = {17: 1, 29: 2, 43: 3}[int(row["seed"])]
        seeds, summary = aggregate(self.rows)
        self.assertEqual((len(seeds), len(summary)), (51, 17))
        self.assertEqual(formatted(summary[0]), ("2.000", "1.000"))

    def test_strict_records(self):
        for rows in [
            self.rows[:-1],
            self.rows + [self.rows[0]],
            [dict(self.rows[0], value="nan"), *self.rows[1:]],
            [dict(self.rows[0], seed=18), *self.rows[1:]],
        ]:
            with self.assertRaises(ValueError):
                aggregate(rows)

    def test_reference(self):
        _, summary = aggregate(self.rows)
        with (ROOT / "results/summary.csv").open() as f:
            reference = list(csv.DictReader(f))
        self.assertEqual([formatted(r) for r in reference], [formatted(r) for r in summary])

    def test_missing_eval_does_not_read_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                report(Path(tmp), Path(tmp) / "out", ROOT / "results/summary.csv")
