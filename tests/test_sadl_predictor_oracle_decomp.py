"""Pre-registered unit tests for Stage-3 predictor-oracle decomposition.

Fast, CPU-only; does not run the formal 600-step training or the oracle
planning batch (covered by the separate healthcheck/formal runs and the
read-only artifact tests).
"""

from __future__ import annotations

import copy
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
for _p in (ROOT, EXAMPLES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sadl_predictor_oracle_decomp as s3  # noqa: E402
import sadl_valuehead_planning_compare as vp  # noqa: E402
from tiny_jepa._orby import OrbyWorld  # noqa: E402
from tiny_jepa.model import TinyJEPA  # noqa: E402


def _soft_model():
    return TinyJEPA(latent_dim=32, n_actions=5, seed=0,
                    pred_residual=True, capacity="default")


def _synth_analysis(diffs):
    by_option = {}
    by_cell = {}
    for oid in s3.SELECTED_OPTIONS:
        d = float(diffs[oid])
        l = 0.3
        o = l + d
        by_cell[f"{oid}::learned"] = {
            "metrics": {s3.METRIC_PLAN: {"mean": l}}}
        by_cell[f"{oid}::oracle_dynamics"] = {
            "metrics": {s3.METRIC_PLAN: {"mean": o}}}
        by_option[oid] = {
            "oracle_minus_learned": {
                "pellets_per_episode_difference_oracle_minus_learned": d,
                "learned_mean_pellets_per_episode": l,
                "oracle_dynamics_mean_pellets_per_episode": o,
            }
        }
    return {
        "all_cells_complete": True,
        "by_option": by_option,
        "by_cell": by_cell,
    }


class TestConstantsAndFrozen(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(s3.SEEDS, [139, 140, 141])
        self.assertEqual(s3.SELECTED_OPTIONS,
                         ["value_only_h256", "reward_plus_value_h64"])
        self.assertEqual(s3.DYNAMICS_ORDER,
                         ["learned", "oracle_dynamics"])
        self.assertEqual(len(s3.CELL_ORDER), 4)
        self.assertEqual(s3.TIE_TOL, 1e-12)
        self.assertEqual(len(s3.FROZEN_HASHES), 68)
        self.assertEqual(len(s3.STAGE2_FROZEN_FILES), 19)
        self.assertEqual(s3.FIXED_CONFIG["value_hiddens"], [64, 256])
        self.assertEqual(s3.FIXED_CONFIG["max_seconds"], 1200.0)
        for key in ("steps", "batch", "lr", "sigreg_m", "rollout_steps",
                    "train_episodes", "train_ep_len", "train_seed",
                    "eval_episodes", "eval_ep_len", "eval_seed",
                    "pred_samples", "pred_seed", "value_sigma",
                    "value_imagined", "value_max_rollout", "value_steps",
                    "value_batch", "value_lr", "value_seed",
                    "plan_episodes", "plan_ep_len", "plan_seed",
                    "plan_horizon", "plan_n_samples", "plan_n_elite",
                    "plan_n_iters", "plan_gamma", "reward_value_weight",
                    "value_score_mode", "reward_score_mode"):
            self.assertEqual(s3.FIXED_CONFIG[key], vp.FIXED_CONFIG[key], key)
        self.assertEqual(s3.WORLD_MODEL_SPEC, vp.WORLD_MODEL_SPEC)

    def test_frozen_hashes_current_and_integrity(self):
        snap = s3._integrity_snapshot()
        self.assertTrue(s3._integrity_ok(snap))
        self.assertEqual(snap["frozen_key_files_count"], 68)
        self.assertEqual(
            snap["prior_screening_historical_hashes"]["count"], 48)
        self.assertTrue(snap["prior_screening_historical_hashes"][
            "all_unchanged"])
        self.assertTrue(snap["frozen_key_files_all_unchanged"])


class TestStage2Selection(unittest.TestCase):
    def setUp(self):
        path = os.path.join(ROOT, s3.STAGE2_RESULTS_REL)
        with open(path, "r", encoding="utf-8") as f:
            self.stage2 = json.load(f)
        self.sha = s3._sha(path)

    def test_valid_frozen_selection(self):
        info = s3.validate_stage2_selection(self.stage2, self.sha)
        self.assertEqual(info["selected_options"],
                         ["value_only_h256", "reward_plus_value_h64"])
        self.assertEqual(info["selected_world_model_config_id"], "original")
        self.assertEqual(info["selected_world_model_param_count"], 219461)
        self.assertTrue(info["not_reselected"])
        self.assertEqual(info["best_value_only_option"], "value_only_h256")
        self.assertEqual(info["best_reward_plus_value_option"],
                         "reward_plus_value_h64")
        self.assertEqual(info["best_overall_option"],
                         "reward_plus_value_h64")

    def test_reject_wrong_sha(self):
        with self.assertRaises(ValueError):
            s3.validate_stage2_selection(self.stage2, "0" * 64)

    def test_reject_changed_selection(self):
        bad = copy.deepcopy(self.stage2)
        bad["decision"]["best_value_only_option"]["selected_option_id"] = \
            "value_only_h64"
        with self.assertRaises(ValueError):
            s3.validate_stage2_selection(bad, self.sha)

    def test_reject_changed_mean(self):
        bad = copy.deepcopy(self.stage2)
        bad["decision"]["mean_pellets_by_option"]["value_only_h256"] += 0.01
        with self.assertRaises(ValueError):
            s3.validate_stage2_selection(bad, self.sha)

    def test_reject_changed_model_digest(self):
        bad = copy.deepcopy(self.stage2)
        bad["models"][0]["model_param_digest_before_planning"] = "f" * 64
        with self.assertRaises(ValueError):
            s3.validate_stage2_selection(bad, self.sha)

    def test_reject_changed_head_digest(self):
        bad = copy.deepcopy(self.stage2)
        bad["models"][0]["value_heads"]["64"][
            "param_digest_before_planning"] = "f" * 64
        with self.assertRaises(ValueError):
            s3.validate_stage2_selection(bad, self.sha)

    def test_reject_wrong_seeds(self):
        bad = copy.deepcopy(self.stage2)
        bad["seeds"] = [139, 140]
        with self.assertRaises(ValueError):
            s3.validate_stage2_selection(bad, self.sha)


class TestCompareExact(unittest.TestCase):
    def test_exact(self):
        a = {"x": 1.0, "b": True, "s": "ok", "l": [1, 2.5], "d": {"k": 0.0}}
        b = copy.deepcopy(a)
        out = s3._compare_exact(a, b)
        self.assertTrue(out["all_exact"])
        self.assertEqual(out["max_abs_diff"], 0.0)
        self.assertEqual(out["n_numeric_fields"], 4)

    def test_diff_and_types(self):
        a = {"x": 1.0, "b": True, "l": [1, 2]}
        b = {"x": 1.5, "b": 1, "l": [1, 2, 3]}
        out = s3._compare_exact(a, b)
        self.assertFalse(out["all_exact"])
        self.assertEqual(out["max_abs_diff"], 0.5)
        self.assertTrue(any("bool" in i for i in out["issues"]))
        self.assertTrue(any("len" in i for i in out["issues"]))

    def test_nonfinite(self):
        out = s3._compare_exact({"x": float("nan")}, {"x": float("nan")})
        self.assertFalse(out["all_exact"])
        self.assertTrue(any("nonfinite" in i for i in out["issues"]))


class TestDecide(unittest.TestCase):
    def test_both_scorers(self):
        analysis = _synth_analysis({
            "value_only_h256": 0.2, "reward_plus_value_h64": 0.1})
        res = {"mode": "formal", "run_status": {"complete": True},
               "analysis": analysis}
        dec = s3.decide(res, analysis)
        self.assertEqual(dec["verdict"],
                         "ORACLE_DYNAMICS_IMPROVES_BOTH_SCORERS")
        self.assertEqual(
            dec["predictor_error_contribution_verdict"],
            "PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_BOTH_SCORERS")
        self.assertTrue(dec["complete"])
        self.assertEqual(dec["oracle_minus_learned_by_option"][
            "value_only_h256"], 0.2)

    def test_one_scorer(self):
        analysis = _synth_analysis({
            "value_only_h256": 0.2, "reward_plus_value_h64": -0.1})
        res = {"mode": "formal", "run_status": {"complete": True}}
        dec = s3.decide(res, analysis)
        self.assertEqual(dec["verdict"],
                         "ORACLE_DYNAMICS_IMPROVES_ONE_SCORER")
        self.assertEqual(
            dec["predictor_error_contribution_verdict"],
            "PREDICTOR_DYNAMICS_ERROR_LIMITS_PLANNING_UNDER_ONE_SCORER")

    def test_neither_scorer(self):
        analysis = _synth_analysis({
            "value_only_h256": 0.0, "reward_plus_value_h64": -0.2})
        res = {"mode": "formal", "run_status": {"complete": True}}
        dec = s3.decide(res, analysis)
        self.assertEqual(dec["verdict"],
                         "ORACLE_DYNAMICS_IMPROVES_NEITHER_SCORER")
        self.assertEqual(
            dec["predictor_error_contribution_verdict"],
            "PREDICTOR_DYNAMICS_ERROR_NOT_LIMITING_PLANNING_UNDER_SELECTED_"
            "SCORERS")
        self.assertFalse(dec["oracle_minus_learned_positive_by_option"][
            "value_only_h256"])

    def test_tie_tolerance(self):
        analysis = _synth_analysis({
            "value_only_h256": s3.TIE_TOL,
            "reward_plus_value_h64": s3.TIE_TOL * 2.0})
        res = {"mode": "formal", "run_status": {"complete": True}}
        dec = s3.decide(res, analysis)
        self.assertEqual(dec["verdict"],
                         "ORACLE_DYNAMICS_IMPROVES_ONE_SCORER")

    def test_incomplete(self):
        analysis = _synth_analysis({
            "value_only_h256": 0.2, "reward_plus_value_h64": 0.2})
        analysis["all_cells_complete"] = False
        res = {"mode": "formal", "run_status": {"complete": False}}
        dec = s3.decide(res, analysis)
        self.assertEqual(dec["verdict"], "INCOMPLETE")
        self.assertEqual(dec["predictor_error_contribution_verdict"],
                         "INCOMPLETE")
        self.assertFalse(dec["complete"])

    def test_healthcheck_mode_is_incomplete_decision(self):
        analysis = _synth_analysis({
            "value_only_h256": 0.2, "reward_plus_value_h64": 0.2})
        res = {"mode": "healthcheck", "run_status": {"complete": True}}
        dec = s3.decide(res, analysis)
        self.assertEqual(dec["verdict"], "INCOMPLETE")


class TestOracleAdapterAndView(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = _soft_model()

    def test_clone_snapshot_matches_live_step(self):
        w = OrbyWorld(seed=139)
        snap = s3._capture_world_snapshot(w)
        clone = s3._clone_world_from_snapshot(snap)
        self.assertTrue(s3._world_matches_snapshot(w, snap))
        for action in (0, 3, 1, 4, 2):
            f1, r1 = w.step(action)
            f2, r2 = clone.step(action)
            self.assertTrue(np.array_equal(f1, f2))
            self.assertEqual(r1, r2)
            self.assertTrue(np.array_equal(w.agent, clone.agent))
            self.assertTrue(np.array_equal(w.balls, clone.balls))
            self.assertTrue(np.array_equal(w.pellet, clone.pellet))
            self.assertTrue(s3._rng_state_equal(
                w.rng.bit_generator.state, clone.rng.bit_generator.state))

    def test_adapter_selfcheck(self):
        out = s3._oracle_adapter_selfcheck(
            self.model, horizon=4, seed=139)
        self.assertTrue(out["passed"])
        self.assertEqual(out["max_abs_diff_vs_true_step_encode"], 0.0)
        self.assertTrue(out["source_world_unchanged"])
        self.assertEqual(out["forward_calls"], 4)
        self.assertEqual(out["world_steps"], 4)
        self.assertEqual(out["frames_encoded"], 4)

    def test_adapter_counts_and_cem_iteration_reset(self):
        world = OrbyWorld(seed=9000)
        snap = s3._capture_world_snapshot(world)
        D, nA = 32, 5
        adapter = s3._OraclePredictorAdapter(
            self.model, world, horizon=2)
        actions = [0, 4, 2]
        x = np.zeros((3, D + nA), dtype=np.float32)
        for k, a in enumerate(actions):
            x[k, D + a] = 1.0
        # horizon step 0: 3 clones created from decision snapshot
        out0 = adapter.forward(x)
        self.assertEqual(out0.shape, (3, D))
        self.assertEqual(adapter.decision_resets, 1)
        # horizon step 1: same clones advance
        out1 = adapter.forward(x)
        self.assertEqual(adapter.decision_resets, 1)
        # next CEM iteration: t resets to 0, fresh clones from snapshot
        out2 = adapter.forward(x)
        self.assertEqual(adapter.decision_resets, 2)
        self.assertTrue(np.array_equal(out2, out0))
        self.assertEqual(adapter.forward_calls, 3)
        self.assertEqual(adapter.world_steps, 9)
        self.assertEqual(adapter.frames_encoded, 9)
        self.assertEqual(adapter.encoding_calls, 3)
        # reference true trajectories from fresh clones, same batch K=3
        refs = [s3._clone_world_from_snapshot(snap) for _ in actions]
        frames0, frames1 = [], []
        for k, a in enumerate(actions):
            f0, _ = refs[k].step(a)
            f1, _ = refs[k].step(a)
            frames0.append(f0)
            frames1.append(f1)
        ref0 = self.model.encode_batch(
            np.stack(frames0, axis=0)).astype(np.float32)
        ref1 = self.model.encode_batch(
            np.stack(frames1, axis=0)).astype(np.float32)
        self.assertTrue(np.array_equal(out0, ref0))
        self.assertTrue(np.array_equal(out1, ref1))
        self.assertTrue(s3._world_matches_snapshot(world, snap))

    def test_view_interface_check(self):
        out = s3._oracle_view_interface_check(
            self.model, horizon=4, seed=9000)
        self.assertTrue(out["passed"], out)
        self.assertEqual(out["errors"], [])

    def test_view_blocks_forbidden_heads_and_attrs(self):
        world = OrbyWorld(seed=9000)
        view = s3._OraclePlanningView(
            self.model, world, allow_reward=False, horizon=4)
        for head in ("pellet", "agenth", "dec", "enc", "reward"):
            with self.assertRaises(PermissionError):
                _ = view.nets[head]
        for attr in ("plan", "encode_batch", "agent", "pellet", "world",
                     "simulator", "_model"):
            with self.assertRaises(PermissionError):
                getattr(view, attr)


class TestActionAgreement(unittest.TestCase):
    def test_agreement(self):
        o = [[0, 1, 2, 3], [4, 4, 0, 0]]
        l = [[0, 2, 2, 3], [1, 4, 0, 1]]
        out = s3._action_agreement(o, l)
        self.assertEqual(out["exact_matches"], 5)
        # episode 0: 3/4, episode 1: 2/4 -> mean 0.625
        self.assertAlmostEqual(out["mean"], 0.625)
        self.assertEqual(out["total_steps"], 8)
        self.assertEqual(out["per_episode"], [0.75, 0.5])


if __name__ == "__main__":
    unittest.main(verbosity=2)
