"""Regression cases for the 2026-08-16 registered series, using metadata only."""

from __future__ import annotations

import csv
import json
from copy import deepcopy

import pytest

from courtside_dynamics.experiments import records
from courtside_dynamics.experiments.campaign import (
    CAMPAIGN_RULE_VERSION,
    campaign_decisions,
)
from courtside_dynamics.experiments.campaign_report import (
    campaign_report,
    plot_campaign_history,
)
from courtside_dynamics.training.paddle_diagnosis import EpisodeTrace, diagnosis_record


def _record(total=1_000_000, trained=None, reason=None):
    return records.build_run_record(
        {
            "recipe_name": "PaddleTennis",
            "algorithm": {"name": "SAC"},
            "train_config": {"total_timesteps": total},
        },
        run_id="paddle-run",
        created_at="2026-08-16T12:00:00+00:00",
        status=records.COMPLETED if trained is None else records.EARLY_STOP,
        trained_timesteps=total if trained is None else trained,
        stop_reason=reason,
    )


def _probe(step, *, touches=10, receiving=10, serving=1, doubles=1, error=2.0):
    # Generate the actual writer shape without opening any environment.
    traces = []
    for index in range(200):
        served = index % 2 == 0
        number = index // 2
        episode = index * 30 // 200
        final = (index + 1) * 30 // 200 != episode
        partial = final and episode < 19
        hits = int(number < (serving if served else receiving))
        if not served and number < doubles:
            hits += 1
        traces.append(
            EpisodeTrace(
                serve_side_is_policy=served,
                shots=[],
                policy_hits=hits,
                crossings=0,
                termination="none" if partial else "second_bounce",
                ender="cap" if partial else "policy_never_reached",
                recovery_travel=[],
                ready_errors=[] if served else [error],
                touched_after_bounce=[] if served else [number < touches],
                episode_seed=5200 + episode,
                episode_step=1500 if final else index + 1,
                episode_end="timeout" if final else None,
                episode_len=1500,
                points_per_episode=None,
            )
        )
    return diagnosis_record(
        traces, f"checkpoint@{step}", step=step, run_id="paddle-run"
    )


def _series(n=10, **kwargs):
    return [_probe(i * 100_000, **kwargs) for i in range(1, n + 1)]


def _evaluations(positive=93):
    return [
        {
            "timestep": str(i * 25_000),
            "metric": "legal_hit_count_a_ep_mean",
            "value": "0.25" if i <= positive else "0.0",
        }
        for i in range(1, 121)
    ]


def _seal_history(root, probes, *, reason=None):
    run = _record(probes[-1]["step"], reason=reason)
    records.write_run_record(root, run)
    folder = root / "reports/diagnosis"
    for probe in probes:
        records.write_json_atomic(
            folder / f"diagnosis_probe_{probe['step']}.json", probe
        )
    records.write_sync_manifest(root, run_id=run["run_id"])
    return folder


@pytest.mark.parametrize("fault", ["missing", "modified", "step", "stop", "run"])
def test_replay_needs_matching_sealed_history(tmp_path, fault):
    probes = _series()
    folder = _seal_history(tmp_path, probes)
    run_id = "paddle-run"
    report = campaign_report(tmp_path, run_id=run_id)
    assert report["verdict"] == "PASS", report["issues"]
    assert report["evidence_steps"] == [row["step"] for row in probes]
    assert len(report["evidence_sha256"]) == 11
    probe_path = folder / "diagnosis_probe_300000.json"
    if fault == "missing":
        probe_path.unlink()
    elif fault == "modified":
        probe_path.write_bytes(probe_path.read_bytes() + b" ")
    elif fault == "run":
        run_id = "another-run"
    else:
        changed = {"step": 400_000} if fault == "step" else {"stop_reason": "aborted"}
        records.write_json_atomic(probe_path, {**probes[2], **changed})
        records.write_sync_manifest(tmp_path, run_id=run_id)
    blocked = campaign_report(tmp_path, run_id=run_id)
    assert blocked["verdict"] == blocked["registered_verdict"] == "REVIEW"
    assert blocked["issues"] and 300_000 not in blocked["evidence_steps"]
    if fault != "run":
        assert 1_000_000 in blocked["evidence_steps"]


def test_plot_tracks_booked_probes_and_rejects_changed_history(tmp_path):
    import matplotlib.pyplot as plt

    folder = _seal_history(tmp_path, _series())
    booked = campaign_report(tmp_path, run_id="paddle-run")
    fig = plot_campaign_history(tmp_path, booked=booked)
    try:
        assert list(fig.axes[0].lines[0].get_xdata()) == booked["evidence_steps"]
    finally:
        plt.close(fig)
    (folder / "diagnosis_probe_300000.json").unlink()
    with pytest.raises(ValueError, match="changed"):
        plot_campaign_history(tmp_path, booked=booked)
    partial = campaign_report(tmp_path, run_id="paddle-run")
    with pytest.raises(ValueError, match="consistent"):
        plot_campaign_history(tmp_path, booked=partial)


def test_replay_reads_mechanism_series_from_verified_csv(tmp_path):
    _seal_history(
        tmp_path, _series(30, receiving=80, touches=50, serving=25, doubles=5)
    )
    path = tmp_path / "metrics/eval_info.csv"
    path.parent.mkdir()
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["timestep", "metric", "value"])
        writer.writeheader()
        writer.writerows(_evaluations())
    records.write_sync_manifest(tmp_path, run_id="paddle-run")
    result = campaign_report(tmp_path, run_id="paddle-run")
    assert result["registered_verdict"] == "HELD_OUT_REQUIRED", result
    assert result["bars"]["M"]["value"] == 0.775
    path.write_bytes(path.read_bytes() + b"\n")
    blocked = campaign_report(tmp_path, run_id="paddle-run")
    assert blocked["registered_verdict"] == "REVIEW"
    assert any("eval_info.csv" in issue for issue in blocked["issues"])


@pytest.mark.parametrize(
    ("first", "verdict"), [(5, "PASS"), (6, "MIDDLE"), (9, "MIDDLE")]
)
def test_only_bootstrap_by_500k_can_pass_contact(first, verdict):
    probes = _series(touches=4)
    probes[first - 1] = _probe(first * 100_000, touches=10)
    run_record = _record()
    run_record["selection"] = {"timestep": first * 100_000}
    result = campaign_decisions(probes, run_record=run_record)
    assert result["rule_version"] == CAMPAIGN_RULE_VERSION
    assert result["bars"]["LS-C"]["verdict"] == result["verdict"] == verdict
    assert result["registered_verdict"] == "REVIEW"


@pytest.mark.parametrize(
    ("touches", "receiving", "error", "contact", "stroke", "gradient"),
    [
        (4, 10, 1.99, "FAIL", "PASS", "PASS"),
        (5, 2, 2.4, "MIDDLE", "FAIL", "FAIL"),
        (10, 3, 2.01, "PASS", "MIDDLE", "MIDDLE"),
        (10, 10, 2.0, "PASS", "PASS", "PASS"),
    ],
)
def test_ls1_threshold_inclusivity(
    touches, receiving, error, contact, stroke, gradient
):
    probes = _series(touches=touches, receiving=receiving, error=error)
    bars = campaign_decisions(probes, run_record=_record())["bars"]
    assert bars["LS-C"]["verdict"] == contact
    assert bars["LS-K1"]["verdict"] == stroke
    assert bars["LS-G"]["verdict"] == gradient


def test_early_guard_overrides_a_good_contact_rate():
    run = _record(trained=125_000, reason="degenerate_signal: no hits")
    result = campaign_decisions(_series(1), run_record=run)
    assert result["verdict"] == result["bars"]["LS-C"]["verdict"] == "FAIL"
    assert result["evidence_steps"] == [100_000]
    assert "guard" in result["bars"]["LS-C"]["reason"]
    assert campaign_decisions([], run_record=run)["verdict"] == "REVIEW"
    run["stop_reason"] = None
    assert campaign_decisions(_series(1), run_record=run)["verdict"] == "REVIEW"


def test_guard_on_the_last_evaluation_preserves_a_completed_run(tmp_path):
    reason = (
        "full_budget: trained all 1,000,000 steps; the stop condition also "
        "held at the final evaluation (degenerate_signal: no hits)"
    )
    probes = _series()
    probes[-1]["stop_reason"] = reason
    _seal_history(tmp_path, probes, reason=reason)
    result = campaign_report(tmp_path, run_id="paddle-run")
    assert result["verdict"] == "PASS", result["issues"]
    assert result["stop_reason"] == reason


def test_only_first_million_steps_count_toward_ls1():
    probes = _series(30, receiving=2)
    probes[10] = _probe(1_100_000, receiving=90)
    result = campaign_decisions(probes, run_record=_record(3_000_000))
    assert result["bars"]["LS-K1"]["verdict"] == result["verdict"] == "FAIL"


@pytest.mark.parametrize(
    ("spikes", "verdict"),
    [([], "FAIL"), ([6], "MIDDLE"), ([6, 8], "MIDDLE"), ([6, 7], "PASS")],
)
def test_re3_requires_consecutive_scheduled_observations(spikes, verdict):
    probes = _series(30, receiving=67)
    for i in spikes:
        probes[i - 1] = _probe(i * 100_000, receiving=80)
    result = campaign_decisions(probes, run_record=_record(3_000_000))
    bar = result["bars"]["RE3"]
    assert bar["verdict"] == verdict
    assert bar["consecutive_steps"] == ([600_000, 700_000] if verdict == "PASS" else [])


def test_incomplete_or_reordered_history_keeps_evidence_and_blocks_routing():
    probes = _series()
    del probes[6]
    probes[5] = _probe(600_000, receiving=80)
    probes[6] = _probe(800_000, receiving=80)
    result = campaign_decisions(probes, run_record=_record())
    assert result["verdict"] == "REVIEW"
    assert "700000" in str(result["issues"])
    assert result["evidence_steps"] == [p["step"] for p in probes]
    assert result["bars"]["RE3"]["consecutive_steps"] == []
    intact = _series()
    for sequence in ([], intact[::-1], [intact[0], *intact], intact[:-1]):
        assert campaign_decisions(sequence, run_record=_record())["verdict"] == "REVIEW"


@pytest.mark.parametrize(
    "changes",
    [
        {"schema": "obsolete"},
        {"run_id": "sibling"},
        {"mode": "one_point"},
        {"episode_len": 1499},
        {"points_per_episode": 1},
        {"player": "oracle"},
        {"episode_records": []},
        {"episodes": 29},
        {"seed_start": 5201},
        {"seed_stop": 5231},
        {"step": True},
        {"metrics": None},
        {"metrics": {"unsafe_terminations": 1}},
        {"metrics": {"receiving_points": 0}},
        {"metrics": {"partial_points": 31}},
        {"metrics": {"ready_error_mean": float("inf")}},
        {"metrics": {"touched_after_bounce_rate": float("nan")}},
        {"metrics": {"touched_after_bounce_samples": 0}},
        {"metrics": {"k1_receiving_count": True}},
        {"metrics": {"k1_receiving_survival": 0.9}},
        {"metrics": {"k2_either_survival": 0.9}},
    ],
)
def test_bad_probe_cannot_trigger_a_decision(changes):
    probes = _series()
    if isinstance(changes.get("metrics"), dict):
        probes[2]["metrics"].update(changes["metrics"])
    else:
        probes[2].update(changes)
    result = campaign_decisions(probes, run_record=_record())
    assert result["verdict"] == result["registered_verdict"] == "REVIEW"
    assert result["issues"] and 300_000 not in result["evidence_steps"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "changes",
    [
        {"schema": "obsolete"},
        {"run_id": None},
        {"status": "crashed"},
        {"algo": {"name": "PPO"}},
        {"algo": None},
        {"recipe": "WallBall"},
        {"budget": {}},
        {"warm_start": {"source_run_dir_name": "sibling"}},
        {"stop_reason": 42},
        {"stop_reason": "degenerate_signal: no hits"},
        {"stop_reason": "crashed: failed"},
        {"stop_reason": "full_budget: "},
    ],
)
def test_only_a_registered_from_scratch_record_can_pass_ls1(changes):
    result = campaign_decisions(_series(), run_record={**_record(), **changes})
    assert result["verdict"] == "REVIEW"
    assert result["issues"]


def test_registered_stop_and_held_out_are_separate_from_the_ls1_gate():
    run = _record(3_000_000)
    probes = _series(30, receiving=80, touches=41, serving=12, doubles=1)
    rows = _evaluations()
    original = deepcopy((run, probes, rows))
    result = campaign_decisions(probes, run_record=run, evaluations=rows)
    assert (run, probes, rows) == original
    assert result["verdict"] == "PASS"
    assert result["registered_verdict"] == "STOP_AMEND"
    assert result["bars"]["M"]["value"] == 0.775
    assert result["bars"]["RE1"]["verdict"] == "FAIL"
    assert result["bars"]["RK1"]["verdict"] == "FAIL"
    assert result["bars"]["RS2"]["verdict"] == "MIDDLE"
    probes[29] = _probe(3_000_000, receiving=80, touches=50, serving=0, doubles=5)
    result = campaign_decisions(probes, run_record=run, evaluations=rows)
    assert result["registered_verdict"] == "HELD_OUT_REQUIRED"
    assert result["bars"]["RK1"]["step"] == 3_000_000
    result = campaign_decisions(probes, run_record=run, evaluations=_evaluations(59))
    assert result["registered_verdict"] == "STOP_AMEND"
    assert result["bars"]["M"]["verdict"] == "FAIL"


def test_missing_ambiguous_or_invalid_mechanism_history_blocks_booking_only():
    probes = _series(30, receiving=80, touches=50, serving=25, doubles=5)
    run = _record(3_000_000)
    rows = _evaluations()
    invalid = [*rows[:-1], {**rows[-1], "value": "nan"}]
    for data in ([], rows[1:], rows[::-1], _evaluations(60), invalid, rows + rows[:1]):
        result = campaign_decisions(probes, run_record=run, evaluations=data)
        assert result["verdict"] == "PASS"
        assert result["registered_verdict"] == "REVIEW"
        assert result["registered_issues"]


def test_late_improvement_cannot_unlock_a_failed_from_scratch_run():
    probes = _series(30, receiving=80, touches=50, serving=25, doubles=5)
    probes[:10] = _series(touches=4)
    run = _record(3_000_000)
    result = campaign_decisions(probes, run_record=run, evaluations=_evaluations())
    assert result["verdict"] == "FAIL"
    assert result["registered_verdict"] == "REVIEW"
    assert "LS1" in str(result["registered_issues"])


@pytest.mark.parametrize(
    "damage", ["seed", "unsafe", "partial", "points", "termination"]
)
def test_episode_details_must_support_the_aggregate(damage):
    probes = _series()
    episode = probes[0]["episode_records"][3]
    if damage == "seed":
        episode["seed"] += 1
    elif damage == "unsafe":
        episode["stop_reason"] = "unsafe_physics"
    elif damage == "partial":
        episode["points"][-1]["partial"] = False
    elif damage == "points":
        episode["points"] = []
    else:
        # The decision ignores a missing value, so check what the record says.
        endings = [point["termination"] for point in episode["points"][-2:]]
        assert endings == ["second_bounce", "none"]
        episode["points"][-1]["termination"] = "nonfinite_state"
    result = campaign_decisions(probes, run_record=_record())
    assert result["verdict"] == "REVIEW"
    assert result["issues"]


@pytest.mark.parametrize(
    "damage",
    ["missing_reason", "short", "missing_end", "short_end", "order", "partial"],
)
def test_continuous_probe_requires_point_history_through_timeout(damage):
    probes = _series()
    episode = probes[2]["episode_records"][-1]
    points = episode["points"]
    if damage == "missing_reason":
        del episode["stop_reason"]
    elif damage == "short":
        episode["steps"] -= 1
    elif damage == "missing_end":
        del points[-1]["end_step"]
    elif damage == "short_end":
        points[-1]["end_step"] -= 1
    elif damage == "order":
        points[0], points[1] = points[1], points[0]
    else:
        points[0]["partial"] = True
        probes[2]["metrics"]["partial_points"] += 1
    result = campaign_decisions(probes, run_record=_record())
    assert result["verdict"] == "REVIEW"
    assert 300_000 not in result["evidence_steps"]
    assert 400_000 in result["evidence_steps"]


def test_matching_edited_rate_and_count_still_need_point_evidence():
    probes = _series(touches=4)
    probes[0]["metrics"].update(
        touched_after_bounce_count=10, touched_after_bounce_rate=0.10
    )
    result = campaign_decisions(probes, run_record=_record())
    assert result["verdict"] == "REVIEW"
    assert "touched_after_bounce_count" in str(result["issues"])
