"""scripts/seed_demo.py: fake demo runs in the trainer's own record and metrics formats."""
import json

import pytest

from scripts import seed_demo as S
from ttf import results as R


def _write_metrics(root):
    ids = S.write_demo_runs(str(root), seed=0, steps=200)
    assert len(ids) == 3
    runs = {}
    for name in ("demo-ttf", "demo-bitnet", "demo-fp32"):
        recs = R.load(str(root / name / "records.jsonl"))
        run = [r for r in recs if r["type"] == "run"][0]
        runs[name] = run
        assert run["id"] == ids[("demo-ttf", "demo-bitnet", "demo-fp32").index(name)]
        curve = R.load_curve(str(root / name / "metrics.jsonl"), "val_loss")
        assert curve and max(curve) == 200 and curve[200] < curve[min(curve)]
        res = [r for r in recs if r["type"] == "result"]
        assert res and res[0]["metric"] == "val_train"
        assert abs(res[0]["value"] - curve[200]) < 1e-9
    return runs


def test_seed_demo_runs_and_ingest(tmp_path):
    runs = _write_metrics(tmp_path)
    diffs = {k for k, _, _ in R.config_diffs(runs["demo-ttf"]["config"], runs["demo-fp32"]["config"])}
    assert diffs <= {"mode", "lr", "min-lr"} and "mode" in diffs
    assert R.config_diffs(runs["demo-ttf"]["config"], runs["demo-bitnet"]["config"]) != []
    db = str(tmp_path / "db.jsonl")
    added, _ = R.ingest([str(tmp_path / n / "records.jsonl")
                         for n in ("demo-ttf", "demo-bitnet", "demo-fp32")], db)
    assert added >= 3
    cur = R.current(R.load(db))
    vals = {R.latest_results(cur, runs[n]["id"])["val_train"] for n in runs}
    assert len(vals) == 3


def test_seed_demo_deterministic_and_refuses_overwrite(tmp_path):
    S.write_demo_runs(str(tmp_path), seed=3, steps=50)
    first = R.load_curve(str(tmp_path / "demo-ttf" / "metrics.jsonl"), "val_loss")
    with pytest.raises(FileExistsError):
        S.write_demo_runs(str(tmp_path), seed=3, steps=50)
    S.write_demo_runs(str(tmp_path), seed=3, steps=50, force=True)
    again = R.load_curve(str(tmp_path / "demo-ttf" / "metrics.jsonl"), "val_loss")
    assert first == again
    S.write_demo_runs(str(tmp_path), seed=4, steps=50, force=True)
    other = R.load_curve(str(tmp_path / "demo-ttf" / "metrics.jsonl"), "val_loss")
    assert first != other


def test_seed_demo_final_line_off_grid(tmp_path):
    """steps not a multiple of 10 (or of the eval interval) still ends with the trainer's final line"""
    S.write_demo_runs(str(tmp_path), seed=0, steps=25)
    lines = [json.loads(x) for x in (tmp_path / "demo-ttf" / "metrics.jsonl").read_text().splitlines()]
    finals = [x for x in lines if x.get("final")]
    assert len(finals) == 1 and finals[0]["step"] == 25 and finals[0]["val_loss"] == 4.470
    assert R.load_curve(str(tmp_path / "demo-ttf" / "metrics.jsonl"), "val_loss")[25] == 4.470
    assert R.load_curve(str(tmp_path / "demo-ttf" / "metrics.jsonl"), "loss")[25]


def test_seed_demo_cli(tmp_path, capsys):
    assert S.main([str(tmp_path / "demo"), "--steps", "20"]) == 0
    out = capsys.readouterr().out
    assert "demo-ttf" in out and "results.py" in out
    assert (tmp_path / "demo" / "demo-ttf" / "metrics.jsonl").exists()
    assert json.loads((tmp_path / "demo" / "demo-ttf" / "metrics.jsonl").read_text().splitlines()[0])
