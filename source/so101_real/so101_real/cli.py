# SPDX-License-Identifier: Apache-2.0
"""``so101-real``: record real SO-101 vials episodes to the sim dataset standard. See docs/real-recording.md."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SPLITS = ("train", "val", "test")


def _grid(args):
    from .grid import DEFAULT_GRID, Grid, dump_grid, make_grid
    if args.write:
        DEFAULT_GRID.write_text(dump_grid(make_grid()))
        print(f"wrote {DEFAULT_GRID}")
    g = Grid.load(args.grid or DEFAULT_GRID)
    if args.svg:
        Path(args.svg).write_text(g.svg())
        print(f"wrote {args.svg} (print at 100%)")
    print(f"{g.name}: {len(g.vial_cells)} vial cells ({len(g.cells(True))} held out), {len(g.rack_cells)} rack cells")
    for r in g.rack_cells:
        print(f"  rack {r.id}: x {r.xy[0] * 100:5.1f} cm  y {r.xy[1] * 100:+5.1f} cm  turned {r.yaw_deg:+.0f} deg")
    for c in g.vial_cells:
        print(f"  {c.id}: x {c.xy[0] * 100:5.1f} cm  y {c.xy[1] * 100:+5.1f} cm{'  held out (test)' if c.held_out else ''}")
    return 0


def _schedule(args):
    from .record import grid_of, load_session, make_plan, setup_card
    from .schedule import summary
    session = load_session(args.config)
    plan = make_plan(session, args.split)
    print(summary(plan))
    if args.cards:
        g = grid_of(session)
        for e in plan["plan"]:
            print("\n" + setup_card(e, g))
    if args.json:
        Path(args.json).write_text(json.dumps(plan, indent=1))
        print(f"wrote {args.json}")
    return 0


def _record(args):
    from .record import record_session
    return record_session(args)


def _check(args):
    from .check import check_dataset
    problems, report = check_dataset(args.root, args.reference)
    print(json.dumps(report, indent=1))
    for p in problems:
        print("PROBLEM:", p)
    print("CHECK", "FAIL" if problems else "PASS", f"({len(problems)} problems)")
    return 1 if problems else 0


def _finalize(args):
    from .check import check_dataset
    from .finalize import finalize
    out = finalize(args.raw_root, args.out, args.repo_id)
    print(f"wrote {out}")
    problems, _ = check_dataset(out, args.reference)
    for p in problems:
        print("PROBLEM:", p)
    print("CHECK", "FAIL" if problems else "PASS", f"({len(problems)} problems)")
    return 1 if problems else 0


def main(argv=None) -> int:
    from .record import DEFAULT_LOCAL_CONFIG, DEFAULT_SESSION_CONFIG
    p = argparse.ArgumentParser(prog="so101-real", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("grid", help="list the table cells, write a printable SVG")
    g.add_argument("--grid", help="grid YAML (default: configs/grid_v1.yaml)")
    g.add_argument("--svg", help="write a 1:1 SVG of the cells to this file")
    g.add_argument("--write", action="store_true", help="regenerate configs/grid_v1.yaml from make_grid()")
    g.set_defaults(func=_grid)

    s = sub.add_parser("schedule", help="print a split's plan (test: the so101_eval layouts)")
    s.add_argument("--split", choices=SPLITS, required=True)
    s.add_argument("--config", default=str(DEFAULT_SESSION_CONFIG))
    s.add_argument("--cards", action="store_true", help="print every episode's setup")
    s.add_argument("--json", help="write the plan to this file")
    s.set_defaults(func=_schedule)

    r = sub.add_parser("record", help="record a session of planned episodes")
    r.add_argument("--split", choices=("train", "val"), required=True)
    r.add_argument("--session", type=int, required=True, help="session number: dataset <name>_<split>_sNN")
    r.add_argument("--config", default=str(DEFAULT_SESSION_CONFIG))
    r.add_argument("--local", default=str(DEFAULT_LOCAL_CONFIG), help="machine settings (untracked)")
    r.add_argument("--dry_run", action="store_true", help="print the first lerobot-record command and stop")
    r.set_defaults(func=_record)

    c = sub.add_parser("check", help="check a dataset against the standard and a sim dataset")
    c.add_argument("root")
    c.add_argument("--reference", default="filesmuggler/so101_vials_lang_big_v1",
                   help="sim dataset (local folder or Hub repo) to compare with")
    c.set_defaults(func=_check)

    f = sub.add_parser("finalize", help="drop kept-out episodes, renumber labels, set the standard robot_type")
    f.add_argument("raw_root")
    f.add_argument("--out", help="default: the raw folder without _raw")
    f.add_argument("--repo_id", help="default: the session's repo id from its run record")
    f.add_argument("--reference", default="filesmuggler/so101_vials_lang_big_v1")
    f.set_defaults(func=_finalize)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
