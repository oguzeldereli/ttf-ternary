"""Write fake demo runs so the results commands can be tried before any training.

    python scripts/seed_demo.py [OUT_DIR] [--seed N] [--steps N] [--force]

OUT_DIR (default demo-runs/) gets one run directory per method of the demo recipe
(demo-15m: TTF, BitNet b1.58, full precision), each with records.jsonl in the
trainer's format and a metrics.jsonl curve converging to that method's final
validation loss in the README quickstart table (3-seed means). Train lines are
written every 10 steps, eval lines at the recipe's eval interval, and the final
line closes the file, mirroring the trainer's line order and step range. The
records say so in their purpose: this is seed data for offline command
practice, not training output. Refuses to overwrite existing demo files unless
--force is given (which rewrites only those files in the three dirs).
"""
import argparse, json, math, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ttf import results as R   # noqa: E402

_BASE = {"preset": "s15", "seq-len": 1024, "batch-size": 16, "accum": 1, "warmup": 60,
         "eval-interval": 200, "eval-iters": 20, "ttf-rank": 256, "ttf-theta": 16}
# name, config beyond the shared base, final validation loss the curve converges to
# (the README quickstart table: 3 seeds each on the demo recipe)
_DEMOS = (("demo-ttf", {"mode": "ttf", "lr": 3e-3, "min-lr": 3e-4}, 4.470),
          ("demo-bitnet", {"mode": "bitnet", "lr": 3e-3, "min-lr": 3e-4}, 4.522),
          ("demo-fp32", {"mode": "fp32", "lr": 1.5e-3, "min-lr": 1.5e-4}, 4.463))
_TOKENS_PER_STEP = _BASE["accum"] * _BASE["batch-size"] * _BASE["seq-len"]


def _curve(rng, final, step, start, tau, noise):
    return final + (start - final) * math.exp(-step / tau) + rng.gauss(0.0, noise)


def write_demo_runs(root, seed=0, steps=1200, force=False):
    """write the three demo run directories under root; returns their run ids in
    _DEMOS order. Raises FileExistsError when a target file is already there and
    force is not set."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    targets = [(name, os.path.join(root, name)) for name, _, _ in _DEMOS]
    present = [os.path.join(d, f) for _, d in targets for f in ("records.jsonl", "metrics.jsonl")
               if os.path.exists(os.path.join(d, f))]
    if present and not force:
        raise FileExistsError(f"{present[0]} already exists (use --force to rewrite the demo files)")
    for p in present:
        os.remove(p)
    ids = []
    for i, (name, extra, final) in enumerate(_DEMOS):
        out_dir = os.path.join(root, name)
        os.makedirs(out_dir, exist_ok=True)
        config = {**_BASE, **extra, "steps": steps}
        lg = R.RunLog(out_dir, name, config,
                      purpose="seed demo data, not a real training run", steps=steps)
        if lg.id is None:
            raise RuntimeError(f"run record not written for {name} in {out_dir}")
        rng = random.Random(seed * 1000 + i)
        val_final = final
        with open(os.path.join(out_dir, "metrics.jsonl"), "w") as f:
            def emit(step, **kw):
                f.write(json.dumps({"step": step, **kw}) + "\n")
            lg.event("running", 0)
            def emit_train(step):
                base = final + 0.3 + (6.5 - final - 0.3) * math.exp(-step / 250)
                emit(step, loss=base + rng.gauss(0.0, 0.03), loss_mean=base + rng.gauss(0.0, 0.01),
                     lr=extra["lr"], touched_origin=0, tokens=(step + 1) * _TOKENS_PER_STEP)
            # the trainer's shape: train lines for steps 0..steps-1, evals at step > 0
            # multiples of the eval interval, then one val-only final line at step == steps
            for step in range(0, steps, 10):
                emit_train(step)
                if step > 0 and step % _BASE["eval-interval"] == 0:
                    v = _curve(rng, final, step, 6.2, 300, 0.01)
                    emit(step, val_loss=v, val_ppl=math.exp(v))
            emit(steps, val_loss=val_final, val_ppl=math.exp(val_final), final=True)
        lg.result("val_train", val_final, n=_BASE["eval-iters"] * max(_BASE["batch-size"], 16), step=steps)
        lg.event("finished", steps)
        ids.append(lg.id)
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default="demo-runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--force", action="store_true", help="rewrite demo files that are already there")
    a = ap.parse_args(argv)
    try:
        ids = write_demo_runs(a.out, seed=a.seed, steps=a.steps, force=a.force)
    except (FileExistsError, ValueError, OSError) as e:
        print(f"seed_demo: {e}", file=sys.stderr)
        return 2
    for (name, _, final), rid in zip(_DEMOS, ids):
        print(f"{name}: {rid}  (val_train {final})")
    print("try:")
    print(f"  python scripts/results.py --db {a.out}/runs.jsonl ingest {a.out}/*/records.jsonl")
    print(f"  python scripts/results.py --db {a.out}/runs.jsonl table --metric val_train")
    print(f"  python scripts/results.py --db {a.out}/runs.jsonl diff demo-ttf demo-fp32")
    print(f"  python scripts/results.py curves {a.out}/demo-ttf {a.out}/demo-fp32 --metric val_loss")
    return 0


if __name__ == "__main__":
    sys.exit(main())
