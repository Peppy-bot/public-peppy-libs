import json

from intelligence_eval import validate as validate_module


async def test_resume_keeps_finished_scenarios_and_redoes_named_ones(tmp_path, monkeypatch):
    calls = []

    async def fake_scenario(sim, robot, family, seed, out_dir):
        calls.append(f"{family}-s{seed}")
        return {"family": family, "seed": seed, "accepted": True, "judge_tests": [{"case": "goal", "ok": True, "got": True}], "run": len(calls)}

    monkeypatch.setattr(validate_module, "validate_scenario", fake_scenario)
    episodes = [("T1", 0), ("T2", 1), ("T3", 0)]
    await validate_module.validate(None, None, episodes[:2], tmp_path, "dev")
    assert calls == ["T1-s0", "T2-s1"]
    report = await validate_module.validate(None, None, episodes, tmp_path, "dev", resume=True, redo={"T2-s1"})
    assert calls == ["T1-s0", "T2-s1", "T2-s1", "T3-s0"]
    assert [(item["family"], item["seed"], item["run"]) for item in report["scenarios"]] == [("T1", 0, 1), ("T2", 1, 3), ("T3", 0, 4)]
    saved = json.loads((tmp_path / "validation.json").read_text())
    assert saved["totals"]["accepted"] == 3 and saved["resumed_at"]
