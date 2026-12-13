"""The results database (ttf/results.py): records, supersedes, ingest, the run log."""
import json, sys

import pytest

from ttf import results as R


def test_make_validate_append_load(tmp_path):
    db = str(tmp_path / "runs.jsonl")
    rid = R.add("run", db, name="x", config={"a": 1})
    R.add("result", db, run=rid, metric="val_train", value=2.5)
    recs = R.load(db)
    assert [r["type"] for r in recs] == ["run", "result"] and recs[1]["run"] == rid
    with pytest.raises(ValueError):
        R.make("nonsense")


def test_supersedes_and_ingest(tmp_path):
    db, other = str(tmp_path / "db.jsonl"), str(tmp_path / "rec.jsonl")
    n1 = R.add("note", db, text="a")
    R.add("note", db, text="b", supersedes=n1)
    assert R.current(R.load(db))[n1]["text"] == "b"
    n3 = R.add("note", db, text="c", supersedes=R.load(db)[-1]["id"])   # a correction of the correction
    cur = R.current(R.load(db))
    assert cur[n1]["text"] == "c" and cur[n1]["id"] == n3 and len(cur) == 1
    rid = R.add("run", other, name="y")
    assert R.ingest([other], db) == (1, 0)
    assert R.ingest([other], db) == (0, 1)          # idempotent
    assert rid in {r["id"] for r in R.load(db)}


def test_damaged_line_skipped(tmp_path):
    db = tmp_path / "db.jsonl"
    db.write_text(json.dumps(R.make("note", text="ok")) + "\n{broken\n")
    assert len(R.load(str(db))) == 1


def test_runlog(tmp_path):
    lg = R.RunLog(str(tmp_path), "run1", {"lr": 1e-3}, steps=10)
    lg.event("running", 0); lg.result("val_train", 3.0, step=10); lg.event("finished", 10)
    recs = R.load(str(tmp_path / "records.jsonl"))
    assert [r["type"] for r in recs] == ["run", "event", "result", "event"]
    assert R.run_of(str(tmp_path))[0] == lg.id


def test_notes_apart(tmp_path, monkeypatch):
    """without a path, notes go to NOTES and the measurements to DB; load() reads both"""
    monkeypatch.setattr(R, "DB", str(tmp_path / "runs.jsonl")); monkeypatch.setattr(R, "NOTES", str(tmp_path / "notes.jsonl"))
    rid = R.add("run", name="z")
    R.append([R.make("note", text="why", runs=[rid]), R.make("result", run=rid, metric="m", value=1.0)])
    assert [r["type"] for r in R.load(R.DB)] == ["run", "result"]
    assert [r["type"] for r in R.load(R.NOTES)] == ["note"]
    assert len(R.load()) == 3


@pytest.mark.parametrize("code,status", [(0, "stopped"), ("bad option", "failed")])
def test_cli_records_an_exit(tmp_path, monkeypatch, code, status):
    """a SystemExit after the run record (--profile, a plug-in) leaves an end event; a normal end is not doubled"""
    from ttf import train as T
    def fake_main():
        T.RUNLOG[0] = R.RunLog(str(tmp_path), "r", {})
        T.RUNLOG[0].event("running", 0)
        raise SystemExit(code)
    monkeypatch.setattr(T, "main", fake_main)
    with pytest.raises(SystemExit):
        T.cli()
    ev = [r for r in R.load(str(tmp_path / "records.jsonl")) if r["type"] == "event"]
    assert [e["status"] for e in ev] == ["running", status]
    T.RUNLOG[0] = None


def test_cli_does_not_double_an_end(tmp_path, monkeypatch):
    from ttf import train as T
    def fake_main():
        T.RUNLOG[0] = R.RunLog(str(tmp_path), "r", {})
        T.RUNLOG[0].event("stopped", 3, "signal")
        raise SystemExit(0)
    monkeypatch.setattr(T, "main", fake_main)
    with pytest.raises(SystemExit):
        T.cli()
    assert [r["status"] for r in R.load(str(tmp_path / "records.jsonl")) if r["type"] == "event"] == ["stopped"]
    T.RUNLOG[0] = None


def test_config_diffs():
    assert R.config_diffs({"a": 1, "b": 2}, {"a": 1, "b": 2}) == []
    assert R.config_diffs({"a": 1, "b": 2, "c": 3}, {"a": 9, "b": 2}) == [("a", 1, 9), ("c", 3, None)]
    assert R.config_diffs(None, {"x": 1}) == [("x", None, 1)]
    assert R.config_diffs({}, {}) == []
    assert R.config_diffs({"a": True}, {"a": 1}) == [("a", True, 1)]   # True == 1, different settings
    nan = float("nan")
    assert R.config_diffs({"lr": nan}, {"lr": nan}) == []


def test_latest_results(tmp_path):
    db = str(tmp_path / "db.jsonl")
    rid = R.add("run", db, name="r")
    R.add("result", db, run=rid, metric="val_train", value=3.0, time="2026-01-01T00:00:00+0000")
    R.add("result", db, run=rid, metric="val_train", value=2.0, time="2026-01-02T00:00:00+0000")
    R.add("result", db, run=rid, metric="wiki_fixed", value=4.0)
    cur = R.current(R.load(db))
    assert R.latest_results(cur, rid) == {"val_train": 2.0, "wiki_fixed": 4.0}
    assert R.latest_results(cur, "nope") == {}
    cur["damaged"] = {"id": "damaged", "type": "result", "run": rid, "metric": "broken"}   # no value
    cur["wordy"] = {"id": "wordy", "type": "result", "run": rid, "metric": "speed", "value": "fast"}
    assert R.latest_results(cur, rid) == {"val_train": 2.0, "wiki_fixed": 4.0}


def test_load_curve(tmp_path):
    p = tmp_path / "metrics.jsonl"
    p.write_text("\n".join([
        json.dumps({"step": 0, "val_loss": 5.0}),
        json.dumps({"step": 10, "val_loss": 4.0}),
        "{broken",
        json.dumps({"step": 10, "val_loss": 3.5}),          # a later line for a step wins
        json.dumps({"step": 20, "loss": 1.0}),               # no val_loss here
        json.dumps({"step": 20, "val_loss": "x"}),           # not a number
        json.dumps([1, 2, 3]),                               # valid JSON, not a record
        json.dumps({"step": True, "val_loss": 9.9}),         # a bool step is not a step
    ]) + "\n")
    assert R.load_curve(str(p), "val_loss") == {0: 5.0, 10: 3.5}
    assert R.load_curve(str(p), "loss") == {20: 1.0}
    assert R.load_curve(str(tmp_path / "missing.jsonl"), "val_loss") == {}
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b'\xff\xfe not utf8\n{"step": 1, "val_loss": 2.0}\n')
    assert R.load_curve(str(bad), "val_loss") == {1: 2.0}


def test_cli_diff_and_curves(tmp_path, monkeypatch, capsys):
    db = str(tmp_path / "db.jsonl")
    a = R.add("run", db, name="run-a", config={"mode": "ttf", "lr": 3e-3, "steps": 100})
    b = R.add("run", db, name="run-b", config={"mode": "bitnet", "lr": 3e-3, "steps": 100})
    R.add("result", db, run=a, metric="val_train", value=4.470)
    R.add("result", db, run=b, metric="val_train", value=4.522)
    import scripts.results as S
    monkeypatch.setattr(sys, "argv", ["results.py", "--db", db, "diff", "run-a", "run-b"])
    S.main()
    out = capsys.readouterr().out
    assert "mode" in out and "ttf" in out and "bitnet" in out
    assert "val_train" in out and "4.47" in out and "0.052" in out   # B - A delta column
    for name, vals in (("run-a", {0: 5.0, 100: 4.5}), ("run-b", {0: 5.0, 100: 4.6})):
        d = tmp_path / name
        d.mkdir()
        (d / "metrics.jsonl").write_text(
            "".join(json.dumps({"step": s, "val_loss": v}) + "\n" for s, v in vals.items()))
    monkeypatch.setattr(sys, "argv", ["results.py", "--db", db, "curves",
                                      str(tmp_path / "run-a"), str(tmp_path / "run-b"),
                                      "--metric", "val_loss"])
    S.main()
    out = capsys.readouterr().out
    assert "100" in out and "4.5" in out and "4.6" in out
    monkeypatch.setattr(sys, "argv", ["results.py", "--db", db, "curves",
                                      str(tmp_path / "run-a"), "--metric", "val_loss", "--stride", "0"])
    with pytest.raises(SystemExit):
        S.main()
    monkeypatch.setattr(sys, "argv", ["results.py", "--db", db, "curves",
                                      str(tmp_path / "run-a"), str(tmp_path / "run-b"),
                                      "--metric", "val_loss", "--stride", "1000"])
    S.main()
    rows = capsys.readouterr().out.splitlines()
    assert len(rows) == 4 and rows[1].split()[0] == "0"      # header + step-0 row + 2 footers
    for sub in ("a", "b"):                                    # duplicate basenames print full paths
        d = tmp_path / sub / "run"
        d.mkdir(parents=True)
        (d / "metrics.jsonl").write_text(json.dumps({"step": 0, "val_loss": 1.0}) + "\n")
    monkeypatch.setattr(sys, "argv", ["results.py", "--db", db, "curves",
                                      str(tmp_path / "a" / "run"), str(tmp_path / "b" / "run"),
                                      "--metric", "val_loss"])
    S.main()
    assert str(tmp_path / "a" / "run") in capsys.readouterr().out


def test_current_skips_records_without_id():
    """a record without an id (hand-written notes, 23 Oct) is left out of current() for validate to report; it raised"""
    from ttf import results as R
    cur = R.current([{"type": "note", "text": "x"}, {"id": "a", "type": "note", "text": "y"}])
    assert list(cur) == ["a"]
