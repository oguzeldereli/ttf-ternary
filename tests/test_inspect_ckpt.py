"""scripts/analysis/inspect_ckpt.py: checkpoint summary, trit histogram, totals."""
import types

import pytest

from scripts.analysis import inspect_ckpt as I


def test_value_histogram():
    assert I.value_histogram([-1, 0, 1, 1, 0]) == {-1: 1, 0: 2, 1: 2}
    assert I.value_histogram([-1.0, 0.0, 1.0]) == {-1: 1, 0: 1, 1: 1}
    assert I.value_histogram([0, 2]) is None
    assert I.value_histogram([0.5]) is None
    assert I.value_histogram([]) is None


def test_summarize_blob_totals_and_ternary():
    blob = {"step": 7, "mode": "ttf", "cfg": {"dim": 8},
            "model": {"w": [-1, 0, 1, 1], "b": [0.5, 2.0]},
            "opt": {"ignored": 1}}
    s = I.summarize_blob(blob)
    assert s["step"] == 7 and s["mode"] == "ttf" and s["cfg"] == {"dim": 8}
    assert s["total_params"] == 6 and s["n_tensors"] == 2
    assert s["ternary"] == {-1: 1, 0: 1, 1: 2, "total": 4}
    rows = {r["name"]: r for r in s["tensors"]}
    assert rows["w"]["zeros"] == 1 and rows["w"]["min"] == -1 and rows["w"]["max"] == 1
    assert rows["b"]["hist"] is None


def test_summarize_blob_cfg_object_and_missing_model():
    blob = {"step": 0, "mode": "fp32", "cfg": types.SimpleNamespace(dim=8, layers=2),
            "model": {"w": {"numel": 3, "dtype": "float32", "values": None}}}
    s = I.summarize_blob(blob)
    assert s["cfg"] == {"dim": 8, "layers": 2}
    assert s["by_dtype"] == {"float32": 3} and s["ternary"]["total"] == 0
    with pytest.raises(ValueError, match="model"):
        I.summarize_blob({"step": 1})


def test_torch_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    p = tmp_path / "ckpt.pt"
    torch.save({"step": 3, "mode": "kernel", "cfg": {"dim": 4},
                "model": {"w": torch.tensor([-1, 0, 1]), "b": torch.tensor([0.5, 2.0])},
                "opt": {}}, p)
    s = I.summarize_blob(I.load_blob(str(p), hist=True))
    assert s["step"] == 3 and s["total_params"] == 5
    assert s["ternary"] == {-1: 1, 0: 1, 1: 1, "total": 3}
    light = I.summarize_blob(I.load_blob(str(p)))
    assert light["total_params"] == 5 and light["ternary"]["total"] == 0


def test_empty_tensor_cli(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    p = tmp_path / "ckpt.pt"
    torch.save({"step": 1, "mode": "ttf", "cfg": {}, "model": {"e": torch.empty(0)}}, p)
    assert I.main([str(p), "--hist"]) == 0
    assert "e" in capsys.readouterr().out
    assert I.main([str(p), "--top", "-1"]) == 2


def test_cli_smoke(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    p = tmp_path / "ckpt.pt"
    torch.save({"step": 9, "mode": "ttf", "cfg": {"dim": 4},
                "model": {"w": torch.tensor([-1, 0, 1])}}, p)
    assert I.main([str(p), "--hist"]) == 0
    out = capsys.readouterr().out
    assert "step 9" in out and "mode=ttf" in out and "total 3" in out
