"""The results database from the command line (ttf/results.py; default file results/runs.jsonl or $TTF_RESULTS).

  python scripts/results.py status                          runs whose last event is queued / running (and failed lately)
  python scripts/results.py table --metric wiki_fixed [--runs PATTERN] [--metric fw_fixed ...]
  python scripts/results.py show RUN                        a run's record, events, results and notes (RUN: id or name)
  python scripts/results.py diff RUN_A RUN_B                config keys that differ, and each run's result metrics
  python scripts/results.py curves DIR [DIR ...] --metric M [--stride N]   one metric from each DIR's metrics.jsonl, aligned by step
  python scripts/results.py find TEXT [--tag T] [--type note]
  python scripts/results.py note "TEXT" [--runs a,b] [--tags x,y]
  python scripts/results.py result RUN METRIC VALUE [--n N] [--eval WHAT]
  python scripts/results.py event RUN STATUS [--step S] [--reason R]
  python scripts/results.py ingest FILE [FILE ...]          merge records files (e.g. a run dir's records.jsonl)
  python scripts/results.py validate
"""
import argparse, fnmatch, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ttf import results as R   # noqa: E402


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.6g}"
    s = str(v)
    return s if len(s) <= 60 else s[:59] + "~"


def _one_run(cur, key):
    m = runs_matching(cur, key)
    if len(m) != 1:
        sys.exit(f"run {key!r}: {len(m)} matches {m[:5]}")
    return m[0]


def runs_matching(recs, key):
    """run ids whose id or name matches key (exact, then glob, then substring)"""
    runs = [r for r in recs.values() if r["type"] == "run"]
    for test in (lambda r: key in (r["id"], r["name"]), lambda r: fnmatch.fnmatch(r["name"], key),
                 lambda r: key in r["name"]):
        m = [r["id"] for r in runs if test(r)]
        if m:
            return m
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    t = sub.add_parser("table"); t.add_argument("--metric", action="append", required=True); t.add_argument("--runs", default="*")
    t.add_argument("--sort", default=None)
    s = sub.add_parser("show"); s.add_argument("run")
    d = sub.add_parser("diff"); d.add_argument("run_a"); d.add_argument("run_b")
    c = sub.add_parser("curves"); c.add_argument("dirs", nargs="+"); c.add_argument("--metric", required=True)
    c.add_argument("--stride", type=int, default=1)
    f = sub.add_parser("find"); f.add_argument("text", nargs="?", default=""); f.add_argument("--tag"); f.add_argument("--type")
    n = sub.add_parser("note"); n.add_argument("text"); n.add_argument("--runs", default=""); n.add_argument("--tags", default="")
    r = sub.add_parser("result"); r.add_argument("run"); r.add_argument("metric"); r.add_argument("value", type=float)
    r.add_argument("--n", type=int); r.add_argument("--eval")
    e = sub.add_parser("event"); e.add_argument("run"); e.add_argument("status", choices=R.STATUSES)
    e.add_argument("--step", type=int); e.add_argument("--reason")
    i = sub.add_parser("ingest"); i.add_argument("files", nargs="+")
    sub.add_parser("validate")
    a = ap.parse_args()
    db = a.db
    allrecs = R.load(db)
    cur = R.current(allrecs)

    if a.cmd == "ingest":
        added, skipped = R.ingest(a.files, db)
        print(f"{added} records added, {skipped} already present or invalid")
    elif a.cmd == "validate":
        bad = [(r.get("id"), e) for r in allrecs for e in R.validate(r)]
        ids = [r.get("id") for r in allrecs]
        dup = len(ids) - len(set(ids))
        by = {}
        for r_ in cur.values():
            by[r_.get("type", "?")] = by.get(r_.get("type", "?"), 0) + 1
        print(f"{len(allrecs)} records ({', '.join(f'{v} {k}' for k, v in sorted(by.items()))} in force), "
              f"{len(bad)} malformed, {dup} duplicate ids")
        for x in bad[:20]:
            print("  ", *x)
        sys.exit(1 if bad or dup else 0)
    elif a.cmd == "note":
        print(R.add("note", db, text=a.text, runs=[x for x in a.runs.split(",") if x] or None,
                    tags=[x for x in a.tags.split(",") if x] or None))
    elif a.cmd in ("result", "event"):
        rid = _one_run(cur, a.run)
        if a.cmd == "result":
            print(R.add("result", db, run=rid, metric=a.metric, value=a.value, n=a.n, eval=a.eval))
        else:
            print(R.add("event", db, run=rid, status=a.status, step=a.step, reason=a.reason))
    elif a.cmd == "status":
        last = {}
        for r_ in cur.values():
            if r_.get("type") == "event":   # (notes written by hand may have no type)
                if r_["run"] not in last or r_["time"] >= last[r_["run"]]["time"]:
                    last[r_["run"]] = r_
        for rid, ev in sorted(last.items(), key=lambda kv: kv[1]["time"]):
            if ev["status"] in ("queued", "running"):
                run = cur.get(rid, {})
                print(f"{ev['status']:8s} {ev['time']}  {rid}  step {ev.get('step', '-')}  {run.get('purpose', '')}")
    elif a.cmd == "table":
        ids = runs_matching(cur, a.runs) if a.runs != "*" else [r_["id"] for r_ in cur.values() if r_["type"] == "run"]
        val = {}
        for r_ in cur.values():
            if r_["type"] == "result" and r_["run"] in ids and r_["metric"] in a.metric:
                k = (r_["run"], r_["metric"])
                if k not in val or r_["time"] >= val[k][1]:
                    val[k] = (r_["value"], r_["time"])
        rows = [(rid, [val.get((rid, m), (None,))[0] for m in a.metric]) for rid in ids]
        rows = [x for x in rows if any(v is not None for v in x[1])]
        key = a.sort or a.metric[0]
        j = a.metric.index(key)
        rows.sort(key=lambda x: (x[1][j] is None, x[1][j] if x[1][j] is not None else 0))
        w = max([len(x[0]) for x in rows] + [4])
        print(f"{'run':{w}s}  " + "  ".join(f"{m:>12s}" for m in a.metric))
        for rid, vs in rows:
            print(f"{rid:{w}s}  " + "  ".join(f"{v:12.4f}" if v is not None else f"{'-':>12s}" for v in vs))
    elif a.cmd == "show":
        m = runs_matching(cur, a.run)
        if not m:
            sys.exit(f"no run matches {a.run!r}")
        for rid in m[:5]:
            run = cur[rid]
            print(json.dumps({k: v for k, v in run.items() if k != "config"}, indent=1, default=str))
            if run.get("config"):
                print("config:", " ".join(f"{k}={v}" for k, v in sorted(run["config"].items()) if v not in (None, False, "", 0)))
            for r_ in sorted(cur.values(), key=lambda x: x["time"]):
                if r_["type"] == "event" and r_["run"] == rid:
                    print(f"  event  {r_['time']} {r_['status']} step {r_.get('step', '-')} {r_.get('reason', '')}")
                elif r_["type"] == "result" and r_["run"] == rid:
                    print(f"  result {r_['metric']} = {r_['value']:.4f}" + (f" (n {r_['n']})" if r_.get("n") else ""))
                elif r_["type"] == "note" and (rid in (r_.get("runs") or []) or run["name"] in (r_.get("runs") or [])):
                    print(f"  note   {r_['time']} {r_['text'][:300]}")
    elif a.cmd == "diff":
        pair = [_one_run(cur, a.run_a), _one_run(cur, a.run_b)]
        runs = [cur[x] for x in pair]
        for tag, rid, run in zip("AB", pair, runs):
            head = "  ".join(f"{k}={run[k]}" for k in ("name", "time", "host", "commit", "steps", "tokens")
                             if run.get(k) is not None)
            print(f"{tag} {rid}  {head}")
            extra = "  ".join(f"{k}={run[k]}" for k in ("purpose", "data", "parent") if run.get(k))
            if extra:
                print(f"   {extra}")
        diffs = R.config_diffs(runs[0].get("config"), runs[1].get("config"))
        if diffs:
            print("config differs:")
            for k, va, vb in diffs:
                print(f"  {k}: A={_fmt(va)}  B={_fmt(vb)}")
        else:
            print(f"config identical ({len(runs[0].get('config') or {})} keys)")
        ra, rb = (R.latest_results(cur, x) for x in pair)
        if ra or rb:
            w = max([len(m) for m in set(ra) | set(rb)] + [6])
            print(f"{'metric':{w}s}  {'A':>12s}  {'B':>12s}  {'B-A':>12s}")
            for m in sorted(set(ra) | set(rb)):
                va, vb = ra.get(m), rb.get(m)
                delta = f"{vb - va:.6g}" if va is not None and vb is not None else "-"
                print(f"{m:{w}s}  {_fmt(va):>12s}  {_fmt(vb):>12s}  {delta:>12s}")
    elif a.cmd == "curves":
        if a.stride < 1:
            sys.exit("--stride must be at least 1")
        curves = []
        for dd in a.dirs:
            p = os.path.join(dd, "metrics.jsonl")
            cv = R.load_curve(p, a.metric)
            if not cv:
                sys.exit(f"{dd}: no numeric {a.metric!r} in {p}")
            curves.append((os.path.normpath(dd), cv))
        seen = {}
        for i, (dd, _) in enumerate(curves):
            seen.setdefault(os.path.basename(dd), []).append(i)
        curves = [(dd if len(seen[os.path.basename(dd)]) > 1 else os.path.basename(dd), cv)
                  for dd, cv in curves]
        steps = sorted({s for _, cv in curves for s in cv if s % a.stride == 0})
        heads = [n for n, _ in curves]
        print(f"{'step':>8s}  " + "  ".join(f"{n:>12s}" for n in heads))
        for s in steps:
            print(f"{s:8d}  " + "  ".join(f"{_fmt(cv.get(s)):>12s}" for _, cv in curves))
        for n, cv in curves:
            last = max(cv)
            print(f"{n}: last step {last}  {a.metric} {_fmt(cv[last])}")
    elif a.cmd == "find":
        for r_ in sorted(cur.values(), key=lambda x: x["time"]):
            if a.type and r_["type"] != a.type:
                continue
            if a.tag and a.tag not in (r_.get("tags") or []):
                continue
            blob = json.dumps(r_, default=str)
            if a.text.lower() in blob.lower():
                txt = r_.get("text") or r_.get("name") or f"{r_.get('metric')} {r_.get('value')}"
                print(f"{r_['type']:6s} {r_['time']}  {r_['id']}  {str(txt)[:200]}")


if __name__ == "__main__":
    main()
