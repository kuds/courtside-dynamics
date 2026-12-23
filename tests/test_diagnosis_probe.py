"""The ground-era diagnosis instrument: event walk and attribution.

Smoke-validates ``tools/paddle_tennis_diagnosis_probe.py`` on the
ground oracle (calibration seeds only; the instrument's real subject
-- the learned checkpoint -- runs on Colab). The oracle row doubles as
a numeric self-check: its designed constants must be recoverable from
the instrumented observations.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from courtside_dynamics.envs._paddle_court import (
    GROUND_WAIT_MARGIN,
    scripted_ground_opponent,
)
from courtside_dynamics.envs.tennis_rules import CourtSide
from courtside_dynamics.training.paddle_diagnosis import (
    EpisodeTrace,
    ShotRecord,
    diagnosis_record,
    finalize_diagnosis,
    format_diagnosis,
    opponent_failed,
    plot_diagnosis,
    report,
    run_player,
)


class TestDiagnosisInstrument:
    def test_oracle_reference_row_is_coherent(self):
        traces, _travels = run_player(
            scripted_ground_opponent, episodes=6, seed_start=1000
        )
        assert len(traces) == 6
        # Serve alternation reaches the instrument.
        assert {t.serve_side_is_policy for t in traces} == {True, False}
        for trace in traces:
            # Both sides hit in a real rally trace; every shot record
            # belongs to a side and closed with a known outcome.
            assert trace.shots, "no shots instrumented"
            for shot in trace.shots:
                assert shot.hitter in (CourtSide.A, CourtSide.B)
                assert shot.outcome in (
                    "in",
                    "out",
                    "net",
                    "opponent_hit",
                    "open",
                    "terminal",
                )
            # A recovery window exists for each policy hit whose
            # follow-through completed before the point ended.
            assert len(trace.recovery_travel) <= trace.policy_hits
            assert len(trace.touched_after_bounce) >= 0
            assert trace.ender != ""

    def test_oracle_recovers_designed_wait_margin(self):
        """The bounce-time ready error must reproduce the ground
        oracle's designed wait margin -- the instrument's numeric
        self-check (bring-up measured 0.90 vs the 0.9 constant)."""
        traces, _travels = run_player(
            scripted_ground_opponent, episodes=6, seed_start=1000
        )
        errors = [e for t in traces for e in t.ready_errors]
        assert errors, "no ready-position snapshots instrumented"
        assert abs(float(np.mean(errors)) - GROUND_WAIT_MARGIN) < 0.25
        touched = [x for t in traces for x in t.touched_after_bounce]
        assert touched and np.mean(touched) > 0.9

    def test_statue_policy_reads_as_never_reached(self):
        """Adversarial regression (review 2026-08-08): a policy that
        never moves must be attributed policy_never_reached -- the
        first draft credited the opponent's good shots (or the feed)
        with going out when the untouched ball's second bounce
        skipped past the baseline, inverting H1 evidence into H3."""
        statue = lambda observation: np.zeros(3)  # noqa: E731
        traces, _travels = run_player(statue, episodes=6, seed_start=1000)
        metrics = diagnosis_record(traces, "statue")["metrics"]
        assert metrics["touched_after_bounce_samples"] > 0
        assert metrics["touched_after_bounce_count"] == 0
        assert metrics["touched_after_bounce_rate"] == 0
        receiving = [t for t in traces if not t.serve_side_is_policy]
        assert receiving
        for trace in receiving:
            assert trace.policy_hits == 0
            assert trace.ender == "policy_never_reached", trace.ender
            assert trace.touched_after_bounce == [False]
            # The rules now label the untouched skip-out a second
            # bounce themselves (it was out_of_bounds, which the
            # attribution had to repair from the shot ledger).
            assert trace.termination == "second_bounce", trace.termination

    def test_forced_nonfinite_point_reads_nonfinite(self):
        """The env's forced-nonfinite backstop (a nonfinite observation
        after a finite physics step) leaves the rules snapshot at
        "none"; the trace must still name the unsafe ending -- as its
        termination AND its ender (the ender used to read "cap")."""
        from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
        from courtside_dynamics.training.paddle_diagnosis import run_episode

        env = PaddleTennisEnv()
        try:
            real_get_obs = env._get_obs
            calls = []

            def poisoned():
                calls.append(1)
                obs = real_get_obs().copy()
                if len(calls) > 20:  # finite reset, then blow up mid-point
                    obs[0] = np.nan
                return obs

            env._get_obs = poisoned
            traces, _travels = run_episode(env, scripted_ground_opponent, 1000)
        finally:
            env.close()
        assert len(traces) == 1
        assert traces[0].termination == "nonfinite_state"
        assert traces[0].ender == "nonfinite_state"
        probe = diagnosis_record(traces, "unsafe fixture")
        assert probe["metrics"]["unsafe_terminations"] == 1
        assert probe["metrics"]["partial_points"] == 0
        assert probe["episode_records"][0]["stop_reason"] == "nonfinite_state"
        json.dumps(probe, allow_nan=False)

    def test_fault_touches_are_not_hits(self):
        """Adversarial regression (review 2026-08-08): the frozen
        volley-capable oracle's touches are terminal VOLLEY_RETURN
        faults under ground rules -- they must not count as made hits
        or the exchange-survival table overstates rally exposure."""
        from courtside_dynamics.envs._paddle_court import (
            scripted_lead_charge_opponent,
        )

        traces, _travels = run_player(
            scripted_lead_charge_opponent, episodes=4, seed_start=1000
        )
        for trace in traces:
            if trace.termination == "volley_return":
                policy_fault = trace.ender == "policy_volley_fault"
                if policy_fault:
                    assert trace.policy_hits == 0
                assert all(
                    s.hitter.name != "A" or s.outcome != "open"
                    for s in trace.shots
                    if s.exchange_index > trace.policy_hits
                )

    def test_report_renders(self):
        traces, _travels = run_player(
            scripted_ground_opponent, episodes=2, seed_start=1000
        )
        text = report(traces, "smoke")
        assert "shot ledger" in text
        assert "exchange survival" in text
        assert "ready position" in text
        assert "recovery hold" in text


class TestDiagnosisProbeCallback:
    """Checkpoint-cadence automation: reports written, failures isolated."""

    @staticmethod
    def _stub_model(fail: bool = False):
        class _Stub:
            def get_vec_normalize_env(self):
                return None

            def predict(self, observation, deterministic=True):
                if fail:
                    raise RuntimeError("boom")
                return np.zeros(3), None

        return _Stub()

    def test_writes_reports_at_cadence_and_caches_oracle(self, tmp_path):
        from courtside_dynamics.training.paddle_diagnosis import (
            DiagnosisProbeCallback,
        )

        callback = DiagnosisProbeCallback(
            save_dir=str(tmp_path),
            save_freq=2,
            episodes=2,
            seed_start=1000,
        )
        callback.model = self._stub_model()
        callback.n_calls = 1
        callback.num_timesteps = 100
        assert callback._on_step() is True
        assert not list(tmp_path.iterdir())  # off-cadence: nothing

        callback.n_calls = 2
        callback.num_timesteps = 200
        assert callback._on_step() is True
        names = {p.name for p in tmp_path.iterdir()}
        assert names == {
            "diagnosis_probe_oracle.txt",
            "diagnosis_probe_oracle.json",
            "diagnosis_probe_200.txt",
            "diagnosis_probe_200.json",
        }
        oracle_text = (tmp_path / "diagnosis_probe_oracle.txt").read_text()
        assert "ground oracle" in oracle_text

        # The oracle row is measured once; later triggers add only the
        # new checkpoint file.
        callback.n_calls = 4
        callback.num_timesteps = 400
        assert callback._on_step() is True
        names = {p.name for p in tmp_path.iterdir()}
        assert "diagnosis_probe_400.txt" in names
        assert len(names) == 6
        record = json.loads((tmp_path / "diagnosis_probe_400.json").read_text())
        assert record["step"] == 400
        assert record["mode"] == "one_point"
        assert record["episodes"] == 2
        assert record["seed_start"] == 1000 and record["seed_stop"] == 1002
        assert record["stop_reason"] is None
        assert record["metrics"]["points"] == 2
        assert record["metrics"]["touched_after_bounce_count"] == 0
        assert record["metrics"]["touched_after_bounce_samples"] > 0
        assert record["metrics"]["k1_receiving_count"] == 0
        assert record["metrics"]["k1_receiving_survival"] == 0
        assert (tmp_path / "diagnosis_probe_400.txt").read_text() == format_diagnosis(record) + "\n"
        finalize_diagnosis(tmp_path, step=450, stop_reason="guard")
        assert record == json.loads((tmp_path / "diagnosis_probe_400.json").read_text())
        finalize_diagnosis(tmp_path, step=400, stop_reason="guard")
        final = json.loads((tmp_path / "diagnosis_probe_400.json").read_text())
        assert final["stop_reason"] == "guard"
        assert (tmp_path / "diagnosis_probe_400.txt").read_text() == format_diagnosis(final) + "\n"
        first = json.loads((tmp_path / "diagnosis_probe_200.json").read_text())
        assert first["stop_reason"] is None
        with pytest.raises(ValueError, match="another run"):
            finalize_diagnosis(tmp_path, step=200, run_id="wrong", stop_reason="guard")
        import matplotlib.pyplot as plt

        fig = plot_diagnosis([final, first])
        try:
            np.testing.assert_equal(fig.axes[0].lines[0].get_xdata(), [200, 400])
            np.testing.assert_equal(fig.axes[0].lines[0].get_ydata(), [0, 0])
        finally:
            plt.close(fig)

    def test_probes_through_the_provided_env_factory(self, tmp_path):
        """Both rows (oracle + checkpoint) run on env_fn's env, so a
        run-config [env] override reaches the diagnosis measurements
        instead of a silently different stock env."""
        from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv
        from courtside_dynamics.training.paddle_diagnosis import (
            DiagnosisProbeCallback,
        )

        constructed = []

        def factory():
            constructed.append(1)
            return PaddleTennisEnv()

        callback = DiagnosisProbeCallback(
            save_dir=str(tmp_path),
            save_freq=1,
            episodes=1,
            seed_start=1000,
            env_fn=factory,
        )
        callback.model = self._stub_model()
        callback.n_calls = 1
        callback.num_timesteps = 100
        assert callback._on_step() is True
        assert not callback._disabled
        assert len(constructed) == 2  # oracle row + checkpoint row

    def test_failure_skips_only_its_checkpoint(self, tmp_path, capsys):
        """Review 2026-08-28 §3: one failure used to disable the probe
        for the rest of the run. A failure now costs only its own
        report (logged to the console and a durable failures file),
        and a later success resets the consecutive count."""
        from courtside_dynamics.training.paddle_diagnosis import (
            DiagnosisProbeCallback,
        )

        callback = DiagnosisProbeCallback(
            save_dir=str(tmp_path),
            save_freq=1,
            episodes=1,
            seed_start=1000,
        )
        outcomes = (True, True, False, True, True)
        for step, fail in enumerate(outcomes, start=1):
            callback.model = self._stub_model(fail=fail)
            callback.n_calls = step
            callback.num_timesteps = 100 * step
            assert callback._on_step() is True  # isolated, not raised
            assert not callback._disabled
        names = {p.name for p in tmp_path.iterdir()}
        # Only the successful checkpoint wrote a report.
        assert {n for n in names if n.startswith("diagnosis_probe_")} >= {
            "diagnosis_probe_oracle.txt",
            "diagnosis_probe_300.txt",
        }
        assert not names & {
            "diagnosis_probe_100.txt",
            "diagnosis_probe_200.txt",
            "diagnosis_probe_400.txt",
            "diagnosis_probe_500.txt",
        }
        failures = (tmp_path / "diagnosis_probe_failures.txt").read_text()
        assert failures.count("probe failed") == 4
        assert "at 400 steps (1/3 consecutive)" in failures
        assert "skipping this checkpoint" in capsys.readouterr().out

    def test_three_consecutive_failures_disable(self, tmp_path):
        from courtside_dynamics.training.paddle_diagnosis import (
            DiagnosisProbeCallback,
        )

        callback = DiagnosisProbeCallback(
            save_dir=str(tmp_path),
            save_freq=1,
            episodes=1,
            seed_start=1000,
        )
        callback.model = self._stub_model(fail=True)
        for step in range(1, callback.MAX_CONSECUTIVE_FAILURES + 1):
            assert not callback._disabled
            callback.n_calls = step
            callback.num_timesteps = 100 * step
            assert callback._on_step() is True  # isolated, not raised
        assert callback._disabled
        assert "disabled for the rest of the run" in (
            tmp_path / "diagnosis_probe_failures.txt"
        ).read_text()
        assert not any(
            p.name.startswith("diagnosis_probe_1")
            for p in tmp_path.iterdir()
        )
        # Disabled means quiet: a working model is not probed again.
        callback.model = self._stub_model()
        callback.n_calls = 10
        callback.num_timesteps = 1000
        assert callback._on_step() is True
        assert not (tmp_path / "diagnosis_probe_1000.txt").exists()


def test_continuous_diagnosis_reconciles_point_and_episode_counts(capsys):
    """Every time-limited point remains in its server's denominator."""
    from tools.paddle_tennis_diagnosis_probe import main

    assert main(["--oracle", "--episodes", "2", "--seed-start", "5200", "--json"]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["mode"] == "continuous"
    episodes = row["episode_records"]
    assert [e["seed"] for e in episodes] == [5200, 5201]
    assert [e["steps"] for e in episodes] == [1500, 1500]
    assert all(e["stop_reason"] == "timeout" for e in episodes)
    points = [p for e in episodes for p in e["points"]]
    m = row["metrics"]
    assert m["points"] == len(points)
    assert m["interpoint_boundaries"] == len(points) - len(episodes)
    assert m["partial_points"] == sum(p["partial"] for p in points)
    assert m["unsafe_terminations"] == 0
    assert m["touched_after_bounce_count"] == sum(p["touches"] for p in points)
    assert m["touched_after_bounce_samples"] == sum(
        p["bounce_opportunities"] for p in points
    )
    for side, server in (("receiving", "B"), ("serving", "A")):
        split = [p for p in points if p["server"] == server]
        assert m[f"{side}_points"] == len(split)
        assert m[f"{side}_partial_points"] == sum(p["partial"] for p in split)
        for k in (1, 2, 3):
            hits = sum(p["legal_hits_a"] >= k for p in split)
            assert m[f"k{k}_{side}_count"] == hits
            assert m[f"k{k}_{side}_survival"] == hits / len(split)
        landed = sum(p["first_return"]["landed_in"] for p in split)
        assert m[f"first_in_{side}_count"] == landed
        assert m[f"opponent_failed_{side}_rate"] == (
            m[f"opponent_failed_{side}_count"] / landed
        )
    assert (
        main(
            [
                "--oracle",
                "--episodes",
                "1",
                "--seed-start",
                "1000",
                "--one-point",
                "--json",
            ]
        )
        == 0
    )
    single = json.loads(capsys.readouterr().out)
    assert single["mode"] == "one_point"
    assert single["metrics"]["points"] == 1


def test_cli_replays_the_scheduled_measurement_under_recorded_task(tmp_path, capsys):
    """A real, verified periodic policy reproduces all on-disk point evidence."""
    from courtside_dynamics.experiments.records import verify_run_dir
    from courtside_dynamics.training import train
    from tests._helpers import TINY_EPISODE_LEN, tiny_paddle_config
    from tools.paddle_tennis_diagnosis_probe import main

    cfg = tiny_paddle_config("PPO", tmp_path)
    cfg.total_timesteps = cfg.checkpoint_freq = cfg.eval_freq = 128
    cfg.checkpoint_diagnosis = {"episodes": 2, "seed_start": 1000}
    train(cfg)
    capsys.readouterr()
    assert verify_run_dir(tmp_path).complete
    record = json.loads((tmp_path / "run_record.json").read_text())
    folder = tmp_path / "reports/diagnosis"
    scheduled = json.loads((folder / "diagnosis_probe_128.json").read_text())
    assert scheduled["step"] == 128
    assert scheduled["run_id"] == record["run_id"]
    assert scheduled["stop_reason"] == record["stop_reason"]
    assert scheduled["mode"] == "continuous"
    assert scheduled["episode_len"] == TINY_EPISODE_LEN
    (checkpoint,) = (tmp_path / "checkpoints").glob("*_128_steps.zip")
    assert main(["--model", str(checkpoint), "--json"]) == 0
    rescored = json.loads(capsys.readouterr().out)
    assert rescored["bindings_verified"]
    for key in (
        "step",
        "run_id",
        "mode",
        "episode_len",
        "seed_start",
        "seed_stop",
        "episode_records",
        "metrics",
        "shot_ledger",
    ):
        assert rescored[key] == scheduled[key]


def test_no_opportunity_is_distinct_from_no_touches():
    from courtside_dynamics.envs.paddle_tennis import PaddleTennisEnv

    traces, travels = run_player(
        scripted_ground_opponent,
        episodes=1,
        seed_start=1000,
        env_fn=lambda: PaddleTennisEnv(episode_len=1, points_per_episode=None),
    )
    probe = diagnosis_record(traces, "oracle", interpoint_travels=travels)
    assert probe["metrics"]["partial_points"] == 1
    assert probe["metrics"]["touched_after_bounce_samples"] == 0
    assert probe["metrics"]["touched_after_bounce_rate"] is None
    assert probe["metrics"]["k1_receiving_survival"] is None
    assert probe["metrics"]["k1_serving_survival"] == 0
    assert "nan" not in json.dumps(probe, allow_nan=False).lower()


@pytest.mark.parametrize(
    ("shots", "ender", "expected"),
    [
        # A's first shot has to land in before the opponent can fail.
        ([], "policy_never_reached", None),
        (["a out"], "policy_shot_out", None),
        (["a net"], "policy_shot_net", None),
        (["a in"], "opponent_never_reached", True),
        (["a in"], "opponent_volley_fault", True),
        (["a in"], "racket_b_net", True),
        (["a in", "b net"], "opponent_shot_net", True),
        (["a in", "b out"], "opponent_shot_out", True),
        (["a in", "b open"], "failed_to_cross", True),
        (["a in", "b open"], "double_hit", True),
        # A had its second ball, or the point was cut short.
        (["a in", "b in"], "policy_never_reached", False),
        (["a in", "b open"], "policy_volley_fault", False),
        (["a in"], "cap", False),
        (["a in", "b in", "a in"], "opponent_never_reached", False),
        # The opponent's own first shot does not count as A's.
        (["b in", "a in"], "opponent_never_reached", True),
        (["b in"], "policy_never_reached", None),
    ],
)
def test_when_the_opponent_cost_the_policy_its_second_hit(shots, ender, expected):
    ledger = []
    for shot in shots:
        side, outcome = shot.split()
        ledger.append(
            ShotRecord(
                hitter=CourtSide.A if side == "a" else CourtSide.B,
                exchange_index=1,
                landed_in={"in": True, "out": False}.get(outcome),
            )
        )
    trace = EpisodeTrace(
        serve_side_is_policy=False,
        shots=ledger,
        policy_hits=sum(shot.startswith("a") for shot in shots),
        crossings=0,
        termination=ender,
        ender=ender,
        recovery_travel=[],
        ready_errors=[],
        touched_after_bounce=[],
    )
    assert opponent_failed(trace) is expected
