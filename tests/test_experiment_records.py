"""Check the published summaries without data downloads or hardware."""
import csv
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class ExperimentRecords(unittest.TestCase):
    def test_summaries_and_series(self):
        runs = rows(EXP / "runs.csv")
        self.assertEqual([r["model"] for r in runs], ["M01", "M02", "M03", "M04"])
        for r in runs:
            folder = EXP / r["model"]
            with self.subTest(model=folder.name):
                n = int(r["updates"])
                loss = rows(folder / "loss.csv")
                self.assertEqual([int(x["end_step"]) for x in loss], list(range(100, n+1, 100)))
                self.assertTrue(all(0 < float(x["mean_loss_100_updates"]) < float("inf") for x in loss))
                sampled = rows(folder / "sampling.csv")
                self.assertEqual(sum(int(x["updates"]) for x in sampled), n)
                self.assertEqual(sum(int(x["episodes_total"]) for x in sampled),
                                 sum(int(r[s]) for s in ("train", "validation", "test")))
                i = r["public_id"]
                valid = rows(ROOT / "evaluation" / f"model_{i}_validation.csv" if i else folder / "validation.csv")
                self.assertEqual(len(valid), int(r["validation_count"]))
                self.assertEqual([int(x["step"]) for x in valid], list(range(250, n+1, 250)))
                best = min(valid, key=lambda x: float(x["loss"]))
                self.assertEqual(best["step"], r["lowest_step"])
                self.assertAlmostEqual(float(best["loss"]), float(r["lowest_val_loss"]))
                self.assertAlmostEqual(float(valid[-1]["loss"]), float(r["final_val_loss"]))

    def test_public_model_map(self):
        releases = json.loads((ROOT / "models/releases.json").read_text())["models"]
        public = {r["public_id"]: r for r in rows(EXP / "runs.csv") if r["public_id"]}
        self.assertEqual(set(public), {r["public_model"] for r in releases})
        for item in releases:
            i = item["public_model"]
            record = public[i]
            self.assertEqual(record["model"], f'M{int(item["internal_model"]):02d}')
            frames = 0
            for split in ("train", "validation", "test"):
                manifest = rows(ROOT / "data" / f"model_{i}_{split}_manifest.csv")
                self.assertEqual(len(manifest), int(record[split]))
                frames += sum(int(x["frames"]) for x in manifest)
            self.assertEqual(frames, int(record["frames"]))

    def test_timing(self):
        timing = rows(EXP / "timing.csv")
        self.assertEqual(len(timing), 4)
        for r in timing:
            self.assertLess(int(r["overlap"]), int(r["execute"]))
            self.assertLessEqual(float(r["period_p50_ms"]), float(r["period_p95_ms"]))
            self.assertGreater(float(r["host_inference_mean_ms"]), 0)
