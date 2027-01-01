"""Summarize a trainer checkpoint (ckpt.pt) without building the model.

    python scripts/analysis/inspect_ckpt.py CKPT [--hist] [--json] [--top N]

Prints the saved step, mode, and config, the parameter count per dtype over the
"model" state dict, and (with --hist) per-tensor min/max/mean, zero counts, and
{-1, 0, 1} histograms for tensors whose values are all trit values. Kernel-mode
checkpoints store their trits packed 5 per byte in `wpacked` uint8 tensors;
those bytes are reported separately, never read as values, and never counted
as parameters. --hist reads every other tensor value into host memory, so
leave it off for very large checkpoints when only the totals are needed.
"""
import argparse, dataclasses, json, sys


def value_histogram(values):
    """{-1: n, 0: n, 1: n} when every value is a trit value, else None (an empty tensor reads as None)"""
    hist = {-1: 0, 0: 0, 1: 0}
    seen = False
    for v in values:
        if isinstance(v, bool) or v not in (-1, 0, 1):
            return None
        hist[int(v)] += 1
        seen = True
    return hist if seen else None


def _cfg_dict(cfg):
    if cfg is None:
        return {}
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        return dict(vars(cfg))
    if isinstance(cfg, dict):
        return dict(cfg)
    return {"value": str(cfg)}


def _spec(entry):
    """one state-dict entry as (numel, dtype, values or None, shape); entries are the
    {numel, dtype, values, shape} dicts load_blob builds. Anything else is unsupported."""
    if not isinstance(entry, dict) or "numel" not in entry:
        raise ValueError(f"unsupported state-dict entry of type {type(entry).__name__}")
    return int(entry["numel"]), str(entry.get("dtype", "?")), entry.get("values"), list(entry.get("shape") or [])


def summarize_blob(blob):
    """the summary dict for a loaded checkpoint blob; raises ValueError naming the keys when the
    blob has no usable "model" state dict"""
    model = blob.get("model") if isinstance(blob, dict) else None
    if not isinstance(model, dict):
        keys = sorted(blob) if isinstance(blob, dict) else type(blob).__name__
        raise ValueError(f"no 'model' state dict in checkpoint (keys: {keys})")
    rows, by_dtype, ternary = [], {}, {-1: 0, 0: 0, 1: 0, "total": 0}
    packed_bytes = 0
    for name in sorted(model):
        try:
            numel, dtype, values, shape = _spec(model[name])
        except ValueError as e:
            raise ValueError(f"{name}: {e}") from e
        packed = name.rsplit(".", 1)[-1] == "wpacked"   # kernel-mode trits, packed 5 per byte (ttf/layers.py)
        if packed:
            values = None
            packed_bytes += numel
        row = {"name": name, "numel": numel, "dtype": dtype, "shape": shape, "packed": packed}
        if values is not None:
            row["min"] = min(values) if values else None
            row["max"] = max(values) if values else None
            row["mean"] = sum(values) / len(values) if values else None
            row["zeros"] = sum(1 for v in values if v == 0)
        row["hist"] = value_histogram(values) if values is not None and shape else None
        if row["hist"] is not None:
            for k in (-1, 0, 1):
                ternary[k] += row["hist"][k]
            ternary["total"] += row["hist"][-1] + row["hist"][0] + row["hist"][1]
        by_dtype[dtype] = by_dtype.get(dtype, 0) + numel
        rows.append(row)
    return {"step": blob.get("step"), "mode": blob.get("mode"), "cfg": _cfg_dict(blob.get("cfg")),
            "n_tensors": len(rows), "total_params": sum(r["numel"] for r in rows if not r["packed"]),
            "packed_bytes": packed_bytes,
            "by_dtype": by_dtype, "ternary": ternary, "tensors": rows}


def load_blob(path, hist=False):
    """a checkpoint file as a plain blob: tensors become {numel, dtype, values}, with values read
    only when hist is set"""
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = blob.get("model") if isinstance(blob, dict) else None
    if isinstance(model, dict):
        plain = {}
        for k, v in model.items():
            if torch.is_tensor(v):
                plain[k] = {"numel": int(v.numel()), "dtype": str(v.dtype), "shape": list(v.shape),
                            "values": v.detach().cpu().flatten().tolist() if hist else None}
            else:
                plain[k] = v
        blob = {**blob, "model": plain}
    return blob


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--hist", action="store_true", help="read tensor values (min/max/mean, trit histograms)")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    ap.add_argument("--top", type=int, default=0, help="print only the first N tensors (0: all)")
    a = ap.parse_args(argv)
    if a.top < 0:
        print("inspect_ckpt: --top must be at least 0", file=sys.stderr)
        return 2
    try:
        s = summarize_blob(load_blob(a.ckpt, hist=a.hist))
    except Exception as e:
        print(f"inspect_ckpt: {a.ckpt}: {e}", file=sys.stderr)
        return 2
    if a.top:
        s = {**s, "tensors": s["tensors"][:a.top]}
    if a.json:
        print(json.dumps(s, default=str))
        return 0
    print(f"{a.ckpt}: step {s['step']} mode={s['mode']} tensors {s['n_tensors']} params {s['total_params']:,}")
    if s["packed_bytes"]:
        print(f"packed ternary weights: {s['packed_bytes']:,} bytes (5 trits per byte, not counted above)")
    if s["cfg"]:
        print("cfg: " + " ".join(f"{k}={v}" for k, v in sorted(s["cfg"].items())))
    print("by dtype: " + "  ".join(f"{d} {n:,}" for d, n in sorted(s["by_dtype"].items())))
    t = s["ternary"]
    if t["total"]:
        print(f"ternary values: -1:{t[-1]:,} 0:{t[0]:,} 1:{t[1]:,} total {t['total']:,}")
    rows = s["tensors"][:a.top] if a.top else s["tensors"]
    for r in rows:
        line = f"  {r['name']}  {r['numel']:,}  {r['dtype']}"
        if r.get("min") is not None:
            line += f"  min {r['min']:.4g} max {r['max']:.4g} mean {r['mean']:.4g} zeros {r['zeros']:,}"
        if r["hist"] is not None:
            h = r["hist"]
            line += f"  hist -1:{h[-1]:,} 0:{h[0]:,} 1:{h[1]:,}"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
