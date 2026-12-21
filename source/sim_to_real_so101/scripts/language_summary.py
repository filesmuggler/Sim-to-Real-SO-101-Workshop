# SPDX-License-Identifier: Apache-2.0
"""Print the language-grounding metrics of an eval (host-side, no Isaac Sim).

    python source/sim_to_real_so101/scripts/language_summary.py --root outputs/<run> [--json summary.json]

Reads ``meta/eval_results.jsonl`` of a ``lerobot_eval.py --scenes <language manifest>`` run and prints target
accuracy (overall and per reference type), named and task success, instruction sensitivity, mirror rate, the
confusion by position and the control trials (definitions in utils/language_metrics.py). The eval card gets the
same section from eval_push.py.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "source"))

from sim_to_real_so101.utils.language_metrics import card_section, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path, help="Local eval dataset (lerobot_eval.py --repo_root)")
    ap.add_argument("--json", type=Path, default=None, help="Also write the metrics as JSON here")
    args = ap.parse_args()
    path = args.root / "meta" / "eval_results.jsonl"
    res = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    s = summarize(res)
    if not s["trials"]:
        raise SystemExit(f"{path}: no language trials (was the eval run with a --language scene manifest?)")
    print("\n".join(card_section(s)))
    if args.json:
        args.json.write_text(json.dumps(s, indent=1))
        print(f"metrics written to {args.json}")


if __name__ == "__main__":
    main()
