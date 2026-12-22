# SPDX-License-Identifier: Apache-2.0
"""Compare checkpoints evaluated on the same frozen scene manifest (host-side, no Isaac Sim).

    python source/sim_to_real_so101/scripts/eval_compare.py \
        --root outputs/eval_020k --root outputs/eval_040k [--root ...] [--against previous|first] [--json cmp.json]

Each ``--root`` is one checkpoint's eval dataset (``lerobot_eval.py --scenes <manifest> --repo_root``), in
training order. Prints per checkpoint the success count, rate, standard error and 95% Wilson interval, overall and
by vials on the table, and the deepest phase the failed episodes' target reached. Then, per pair (each checkpoint
against the previous one, or against the first), the paired 2x2 table, the difference in success rate with
Newcombe's paired interval and the exact McNemar p-value. ``--json`` also writes the scene-by-checkpoint outcome
table. Statistics are in utils/eval_stats.py.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "source"))

from sim_to_real_so101.utils.eval_stats import (  # noqa: E402
    PHASES, episode_key, outcomes, paired, phase_pmf, rate,
)


def load(root: Path) -> tuple[str, list[dict]]:
    path = root / "meta" / "eval_results.jsonl"
    res = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    res = [r for r in res if r.get("manifest_episode") is not None]
    if not res:
        raise SystemExit(f"{path}: no manifest episodes (was the eval run with --scenes?)")
    models = {r.get("model") for r in res}
    if len(models) != 1:
        raise SystemExit(f"{path}: episodes of several models {sorted(map(str, models))}; one checkpoint per root")
    return (models.pop() or root.name), res


def fmt_rate(r: dict) -> str:
    if not r["n"]:
        return "–"
    return (f"{r['k']}/{r['n']} = {100 * r['rate']:.1f}% (SE {100 * r['se']:.1f}, "
            f"Wilson 95% {100 * r['wilson_low']:.1f}–{100 * r['wilson_high']:.1f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", action="append", required=True, type=Path,
                    help="One checkpoint's local eval dataset, in training order (repeat the flag)")
    ap.add_argument("--against", choices=("previous", "first"), default="previous",
                    help="Pair each checkpoint with the previous one (default) or with the first")
    ap.add_argument("--metric", choices=("success", "success_any"), default="success",
                    help="success: the named vial placed (default); success_any: any vial from the table placed")
    ap.add_argument("--json", type=Path, default=None, help="Also write everything, with the outcome table, here")
    args = ap.parse_args()

    ckpts = [load(r) for r in args.root]
    names = [n for n, _ in ckpts]
    if len(set(names)) != len(names):
        raise SystemExit(f"two roots have the same model name: {names}")
    outs = {}
    for name, res in ckpts:
        try:
            outs[name] = outcomes(res, args.metric)
        except ValueError as e:
            raise SystemExit(f"{name}: {e}")
    manifests = {k[0] for o in outs.values() for k in o}
    if len(manifests) != 1:
        raise SystemExit(f"the roots were evaluated on different scene manifests {sorted(manifests)}: not comparable")

    summary = {"metric": args.metric, "scene_manifest": manifests.pop(), "checkpoints": [], "pairs": []}
    for name, res in ckpts:
        rows = [r for r in res if r.get(args.metric) is not None]
        by_count = {c: rate(sum(bool(r[args.metric]) for r in rows if r["vials_on_table"] == c),
                            sum(r["vials_on_table"] == c for r in rows))
                    for c in sorted({r["vials_on_table"] for r in rows}, reverse=True)}
        entry = {"model": name, "overall": rate(sum(bool(r[args.metric]) for r in rows), len(rows)),
                 "by_vials_on_table": by_count, "failure_phase": phase_pmf(rows)}
        summary["checkpoints"].append(entry)
        print(f"\n{name}  ({summary['scene_manifest']}, {args.metric})")
        print(f"  all          {fmt_rate(entry['overall'])}")
        for c, r in by_count.items():
            print(f"  {c} on table   {fmt_rate(r)}")
        pmf = entry["failure_phase"]
        if any(v["k"] for v in pmf.values()):
            print("  failures by deepest phase of the target: "
                  + ", ".join(f"{p} {pmf[p]['k']}" for p in PHASES if p != "placed"))
        else:
            print("  failures by deepest phase: not recorded (eval predates phase tracking) or no failures")

    print(f"\nPaired comparisons (each against the {args.against}); exploratory unless planned in advance")
    for i in range(1, len(names)):
        base = names[i - 1] if args.against == "previous" else names[0]
        p = paired(outs[names[i]], outs[base])  # difference = this checkpoint minus the base
        summary["pairs"].append({"first": names[i], "second": base, **p})
        print(f"  {names[i]} vs {base}: {p['pairs']} pairs; both {p['both']}, only {names[i]} {p['only_first']}, "
              f"only {base} {p['only_second']}, neither {p['neither']}; difference "
              f"{100 * p['diff']:+.1f} points (Newcombe 95% {100 * p['newcombe_low']:+.1f} to "
              f"{100 * p['newcombe_high']:+.1f}); McNemar exact p = {p['mcnemar_p']:.4g}"
              + (f"; unpaired: {p['unpaired_first']} / {p['unpaired_second']}"
                 if p["unpaired_first"] or p["unpaired_second"] else ""))

    if args.json:
        meta = {}
        for _, res in ckpts:
            for r in res:
                meta.setdefault(episode_key(r), {"manifest_episode": r["manifest_episode"], "repeat": episode_key(r)[2],
                                                 "scene_seed": r.get("scene_seed"),
                                                 "vials_on_table": r.get("vials_on_table")})
        summary["outcomes"] = [{**meta[k], "outcome": {n: outs[n].get(k) for n in names}} for k in sorted(meta)]
        args.json.write_text(json.dumps(summary, indent=1))
        print(f"\nwritten to {args.json}")


if __name__ == "__main__":
    main()
