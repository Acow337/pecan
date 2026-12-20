"""Tests for rl.py: window splits, TRL prompt/reward adapters, RFT export and CLI."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from pecan_lite import headroom, rl
from pecan_lite.env import ChatCache, EnvConfig, PlanEnv
from pecan_lite.llm import ChatResponse
from pecan_lite.mock import HeuristicChat, plan_reply, standard_steps, synthetic_items
from pecan_lite.oolong import Item


def _fake_item(qid: str, dataset: str, length: int, window_id: str, answer_type: str = "ANSWER_TYPE.LABEL") -> Item:
    return Item(
        id=qid,
        dataset=dataset,
        context_len=length,
        window_id=window_id,
        task_group="counting",
        task="MOST_FREQ",
        answer_type=answer_type,
        question=f"Question {qid}",
        answer="['alpha']",
        context=f"Header for {window_id}\nDate: Jan 01, 2024 || User: 10001 || Instance: apple\nFooter",
    )


class SplitAndDataset(unittest.TestCase):
    def test_split_by_window_never_leaks_a_window(self):
        items = [
            _fake_item(f"{ds}_{length}_{w}_{q}", ds, length, f"w{w}")
            for ds in ("trec_coarse", "spam")
            for length in (4096, 8192)
            for w in range(4)
            for q in range(3)
        ]
        items.append(_fake_item("solo_win", "spam", 16384, "only_w"))  # single-window cell stays in train

        train, val = rl.split_by_window(items, val_fraction=0.25, seed=7)
        train_w = {(i.dataset, i.context_len, i.window_id) for i in train}
        val_w = {(i.dataset, i.context_len, i.window_id) for i in val}
        self.assertEqual(train_w & val_w, set())
        self.assertEqual(len(train) + len(val), len(items))
        self.assertIn(("spam", 16384, "only_w"), train_w)
        # Each 4-window cell puts 1 window in val and 3 in train -> 4 cells * 3 questions = 12 val items
        self.assertEqual(len(val), 12)
        # Deterministic for the same seed
        train2, val2 = rl.split_by_window(items, val_fraction=0.25, seed=7)
        self.assertEqual([i.id for i in val], [i.id for i in val2])
        self.assertEqual([i.id for i in train], [i.id for i in train2])

    def test_build_plan_rows_keeps_context_out_of_rows(self):
        items = synthetic_items(n_docs=2, n_records=40, seed=1)
        rows_sample, imap = rl.build_plan_rows(items, [2, 4, 8], mode="sample", seed=0)
        self.assertEqual(len(rows_sample), len(items))
        self.assertEqual(set(imap), {i.id for i in items})
        for row in rows_sample:
            self.assertEqual([m["role"] for m in row["prompt"]], ["system", "user"])
            self.assertIn("Budget: at most", row["prompt"][1]["content"])
            self.assertNotIn("context", row)
            self.assertIn(row["budget"], (2, 4, 8))

        rows_all, _ = rl.build_plan_rows(items, [2, 4], mode="all")
        self.assertEqual(len(rows_all), len(items) * 2)


class _FailingClient:
    model = "broken"
    temperature = 0.0

    def complete(self, messages, tools=None, *, max_tokens=None) -> ChatResponse:
        raise RuntimeError("vLLM connection reset")


class RewardAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = synthetic_items(n_docs=1, n_records=120, seed=3)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = PlanEnv(HeuristicChat(), config=EnvConfig(workspace_dir=self.tmp.name), cache=ChatCache())
        self.imap = {i.id: i for i in self.items}

    def tearDown(self):
        self.tmp.cleanup()

    def test_extract_completion_text(self):
        self.assertEqual(rl.extract_completion_text("plain"), "plain")
        self.assertEqual(rl.extract_completion_text([{"role": "assistant", "content": "hi"}]), "hi")
        self.assertEqual(rl.extract_completion_text({"content": "box"}), "box")

    def test_batch_scoring_caching_and_logging(self):
        log_path = Path(self.tmp.name) / "rollouts.jsonl"
        reward_fn = rl.PlanReward(self.env, self.imap, workers=4, log_path=log_path)
        self.assertEqual(reward_fn.__name__, "pecan_plan_reward")

        good = json.dumps({"steps": standard_steps()})
        over = json.dumps({"steps": standard_steps()})  # needs 3 calls; given budget 2 -> budget_exceeded
        bad_json = "Just grep the file."
        qid = self.items[0].id

        completions = [
            [{"role": "assistant", "content": good}],
            good,  # identical plan -> hits ChatCache
            [{"role": "assistant", "content": over}],
            bad_json,
        ]
        scores = reward_fn(completions, item_id=[qid, qid, qid, qid], budget=[4, 4, 2, 4])
        self.assertEqual(scores, [1.0, 1.0, 0.0, 0.0])
        m = reward_fn.last_metrics
        self.assertEqual(m["step"], 1)
        self.assertEqual(m["statuses"]["ok"], 2)
        self.assertEqual(m["statuses"]["budget_exceeded"], 1)
        self.assertEqual(m["statuses"]["no_json"], 1)
        self.assertGreater(m["local_cache_hit_rate"], 0.0)
        lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 4)
        self.assertEqual([r["status"] for r in lines], ["ok", "ok", "budget_exceeded", "no_json"])

    def test_endpoint_errors_return_none_by_default(self):
        broken_env = PlanEnv(_FailingClient(), config=EnvConfig(workspace_dir=self.tmp.name), cache=ChatCache())
        good = json.dumps({"steps": standard_steps()})
        qid = self.items[0].id

        masking = rl.PlanReward(broken_env, self.imap, on_error="none")
        self.assertEqual(masking([good], item_id=[qid], budget=[4]), [None])
        self.assertEqual(masking.last_metrics["error_rate"], 1.0)

        zeroing = rl.PlanReward(broken_env, self.imap, on_error="zero")
        self.assertEqual(zeroing([good], item_id=[qid], budget=[4]), [0.0])


class RftExportAndCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_export_rft_filters_ranks_dedupes_and_caps(self):
        items = synthetic_items(n_docs=2, n_records=60, seed=5)
        imap = {i.id: i for i in items}
        plan_cheap = {"steps": [{"type": "bash", "command": "echo cheap"}]}
        plan_pricey = {"steps": [{"type": "bash", "command": "echo pricey"}, {"type": "bash", "command": "echo two"}]}
        samples = [
            # solo arm is ignored
            {"arm": "solo", "id": items[0].id, "budget": 4, "sample": 0, "status": "ok", "reward": 1.0,
             "plan": plan_cheap, "sub_calls": 1, "llm_rounds": 2, "completion": "x"},
            # invalid / over-budget / low reward are ignored
            {"arm": "plan", "id": items[0].id, "budget": 4, "sample": 0, "status": "budget_exceeded", "reward": 0.0,
             "plan": plan_cheap, "sub_calls": 5, "llm_rounds": 3, "completion": json.dumps(plan_cheap)},
            {"arm": "plan", "id": items[0].id, "budget": 4, "sample": 1, "status": "ok", "reward": 0.5,
             "plan": plan_cheap, "sub_calls": 1, "llm_rounds": 2, "completion": json.dumps(plan_cheap)},
            # pricey vs cheap for same (id, budget): cheap must win
            {"arm": "plan", "id": items[0].id, "budget": 4, "sample": 2, "status": "ok", "reward": 1.0,
             "plan": plan_pricey, "sub_calls": 4, "llm_rounds": 3, "completion": "prose\n" + json.dumps(plan_pricey)},
            {"arm": "plan", "id": items[0].id, "budget": 4, "sample": 3, "status": "ok", "reward": 1.0,
             "plan": plan_cheap, "sub_calls": 0, "llm_rounds": 2, "completion": "prose\n" + json.dumps(plan_cheap)},
            # exact duplicate plan
            {"arm": "plan", "id": items[0].id, "budget": 4, "sample": 4, "status": "ok", "reward": 1.0,
             "plan": plan_cheap, "sub_calls": 0, "llm_rounds": 2, "completion": "extra prose\n" + json.dumps(plan_cheap)},
            # second question
            {"arm": "plan", "id": items[1].id, "budget": 4, "sample": 0, "status": "ok", "reward": 1.0,
             "plan": plan_cheap, "sub_calls": 2, "llm_rounds": 3, "completion": json.dumps(plan_cheap)},
        ]
        path = self.root / "samples.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in samples) + "\n", encoding="utf-8")

        examples, info = rl.export_rft([path], imap, max_per_pair=1, canonical=True)
        self.assertEqual(info["kept"], 2)
        by_id = {e["meta"]["id"]: e for e in examples}
        self.assertEqual(by_id[items[0].id]["meta"]["sub_calls"], 0)  # cheaper plan won
        self.assertEqual(by_id[items[0].id]["messages"][2]["content"], json.dumps(plan_cheap))
        self.assertEqual([m["role"] for m in by_id[items[0].id]["messages"]], ["system", "user", "assistant"])

        # max_per_pair=2 keeps both distinct plans for items[0] and drops the exact duplicate of plan_cheap
        examples2, info2 = rl.export_rft([path], imap, max_per_pair=2, canonical=True)
        self.assertEqual((len(examples2), info2["kept"], info2["deduped"]), (3, 3, 1))

        # max_examples caps stratified across answer types
        capped, cap_info = rl.export_rft([path], imap, max_per_pair=2, max_examples=1, seed=0)
        self.assertEqual((len(capped), cap_info["kept"]), (1, 1))

    def test_cli_estimate_smoke_and_export_from_headroom(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(rl.main(["estimate", "--vram", "40"]), 0)
        text = buf.getvalue()
        self.assertIn("Qwen/Qwen3-4B-Instruct-2507", text)
        self.assertIn("40 GB VRAM", text)
        self.assertIn("| 144 MiB | ~24.0 GB | ~10 |", text)
        self.assertIn("| 112 MiB | ~28.6 GB | ~16 |", text)

        # smoke-reward CLI
        buf = io.StringIO()
        log = self.root / "smoke.jsonl"
        with contextlib.redirect_stdout(buf):
            code = rl.main(["smoke-reward", "--mock", "--synthetic", "1", "--budgets", "2", "--samples", "3",
                            "--log", str(log)])
        self.assertEqual(code, 0)
        self.assertIn("Evaluated 6 rollouts", buf.getvalue())
        self.assertEqual(len(log.read_text(encoding="utf-8").splitlines()), 6)

        # headroom -> export-rft end to end
        hr_out = self.root / "hr"
        sft_out = self.root / "sft.jsonl"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(headroom.main([
                "--mock", "--synthetic", "2", "--budgets", "0,3", "--samples", "3", "--out", str(hr_out),
            ]), 0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(rl.main([
                "export-rft", "--samples", str(hr_out / "samples.jsonl"),
                "--synthetic", "2", "--canonical", "--out", str(sft_out),
            ]), 0)
        self.assertIn("Exported", buf.getvalue())
        exported = [json.loads(line) for line in sft_out.read_text(encoding="utf-8").splitlines()]
        self.assertGreater(len(exported), 0)
        self.assertTrue(all(e["meta"]["reward"] >= 1.0 and e["meta"]["status"] == "ok" for e in exported))


if __name__ == "__main__":
    unittest.main()
