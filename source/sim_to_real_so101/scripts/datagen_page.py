# SPDX-License-Identifier: Apache-2.0
"""A small web page to fill a dataset generation config, start the run in the sim container, and follow it.

Runs on the host, on demand (not as a service), on the machine with the `teleop` container:

    uv run --with fastapi --with uvicorn --with pyyaml python source/sim_to_real_so101/scripts/datagen_page.py
    # then open http://127.0.0.1:8765

- The task matrix is a list of checkboxes; ticking a row uncomments its line in the config, unticking comments it
  out. Settings are rewritten in place, so hand edits and comments in the file survive.
- "Start" saves the config and runs ``generate_dataset.py`` in the container (with the code version from git),
  one run at a time. The page shows the progress, the checks and, when upload is ticked, pushes both datasets
  with ``datagen_push.py`` on the host (``--push-python``: an interpreter with LeRobot and huggingface_hub).
- It listens on 127.0.0.1 only.
"""

import argparse
import html
import subprocess
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "source"))

from sim_to_real_so101.utils import datagen as dg  # noqa: E402

CONFIG_DIR = REPO / "source" / "sim_to_real_so101" / "configs" / "datagen"
CONTAINER = "teleop"
CONTAINER_REPO = "/workspace/Sim-to-Real-SO-101-Workshop"
STATE = {"run": None, "proc": None, "push": None, "push_log": ""}
SETTINGS = [  # (key, label, type)
    ("run_name", "Run name", "text"), ("repo_id", "HF repo id (training)", "text"),
    ("val_repo_id", "HF repo id (validation)", "text"), ("episodes", "Training episodes", "int"),
    ("validation_fraction", "Validation fraction", "float"), ("seed", "Seed", "int"),
    ("num_envs", "Parallel envs", "int"), ("task_env", "Task", "text"), ("output_root", "Output folder (datasets/... or outputs/...)", "text"),
]


def to_container_path(output_root: str) -> str:
    """An output folder given as a host path inside one of the container's mounted folders (e.g. the external
    disk that the repo's datasets/ links to) as the path the container uses (datasets/...); else unchanged."""
    p = Path(output_root).expanduser()
    if not p.is_absolute():
        return output_root
    for mount in dg.CONTAINER_MOUNTS:
        try:
            rel = p.resolve().relative_to((REPO / mount).resolve())
        except ValueError:
            continue
        return str(Path(mount) / rel) if str(rel) != "." else mount
    return output_root


def _configs() -> list[Path]:
    return sorted(CONFIG_DIR.glob("*.yaml"))


def _code_version() -> str:
    out = subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty", "--abbrev=12"],
                         capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def _running() -> bool:
    # the bracket keeps the pattern from matching this very command line
    out = subprocess.run(["docker", "exec", CONTAINER, "bash", "-c", "pgrep -f 'scripts[.]generate_dataset' || true"],
                         capture_output=True, text=True)
    return bool(out.stdout.strip())


def _page(cfg_path: Path, message: str = "") -> str:
    import yaml

    text = cfg_path.read_text()
    raw = yaml.safe_load(text)
    enabled = {k for k, v in dg.rows_in_text(text).items() if v}
    try:
        q = dg.quotas(dg.RunConfig.load(cfg_path))
        preview = (f"Training: {sum(q['train']['rows'].values())} episodes, validation: "
                   f"{sum(q['val']['rows'].values())}; eval_split {q['eval_split']:.6f} "
                   f"({'exact per task' if q['exact_eval_split'] else 'approximate per task'}). By vials on the table "
                   f"(train): {q['train']['counts']}")
        per_row = {r: (q["train"]["rows"].get(r, 0), q["val"]["rows"].get(r, 0)) for r in q["train"]["rows"]}
    except Exception as e:  # noqa: BLE001 (shown on the page)
        preview, per_row = f"Config problem: {e}", {}
    opts = "".join(f'<option value="{p.name}" {"selected" if p == cfg_path else ""}>{p.name}</option>' for p in _configs())
    fields = "".join(
        f'<label>{label}<input name="{k}" value="{html.escape(str(raw.get(k, "")))}"></label>' for k, label, _ in SETTINGS)
    try:
        total = int(raw["episodes"]) + round(int(raw["episodes"]) * float(raw.get("validation_fraction", 0.1)))
    except (KeyError, TypeError, ValueError):
        total = ""
    # change it to set the training episodes from the total (it wins over "Training episodes" when both change)
    fields += (f'<label>Total episodes (training + validation)<input name="total_episodes" value="{total}"></label>'
               f'<input type="hidden" name="total_shown" value="{total}">')
    rows, group = [], None
    for row in dg.task_matrix():
        head = f"{row['verb'].capitalize()}, {dg.GROUP_TITLES[row['group']]}"
        if head != group:
            group = head
            rows.append(f"<tr><th colspan=3>{html.escape(head)}</th></tr>")
        dis = "" if row["supported"] else "disabled"
        chk = "checked" if row["id"] in enabled else ""
        n = per_row.get(row["id"])
        note = "" if row["supported"] else f' <span class="note">({html.escape(row["note"])})</span>'
        rows.append(f'<tr><td><input type="checkbox" name="task" value="{row["id"]}" {chk} {dis}></td>'
                    f'<td>{html.escape(row["instruction"])}{note}</td>'
                    f'<td>{"" if not n else f"{n[0]} + {n[1]}"}</td></tr>')
    checked = lambda k: "checked" if raw.get(k) else ""  # noqa: E731
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Dataset generation</title>
<style>body{{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px}}
label{{display:block;margin:4px 0}} label input{{margin-left:8px;width:340px}} table{{border-collapse:collapse}}
td,th{{padding:2px 8px;text-align:left}} th{{padding-top:12px}} .note{{color:#888}}
pre{{background:#f4f4f4;padding:8px;max-height:420px;overflow:auto;font-size:12px}}
.msg{{color:#a40}}</style></head><body>
<h1>Dataset generation</h1><p class="msg">{html.escape(message)}</p>
<form method="get" action="/"><label>Config <select name="config" onchange="this.form.submit()">{opts}</select></label></form>
<form method="post" action="/save">
<input type="hidden" name="config" value="{cfg_path.name}">
<label>Save as (new config file name, optional)<input name="save_as" placeholder="my_run.yaml"></label>
{fields}
<label><input type="checkbox" name="upload_to_hf" {checked("upload_to_hf")} style="width:auto"> Upload both datasets to
HF when generation and checks finish</label>
<label><input type="checkbox" name="private" {checked("private")} style="width:auto"> Private repos</label>
<label>Recovery demos (% of episodes)<input name="recovery" value="0" disabled> needs the recovery controller (#30)</label>
<p>{html.escape(preview)}</p>
<table><tr><th></th><th>Task (instruction)</th><th>train + val</th></tr>{"".join(rows)}</table>
<p><button name="action" value="save">Save config</button> <button name="action" value="start">Save and start</button></p>
</form>
<h2>Run</h2><pre id="status">loading...</pre>
<script>async function poll(){{const r=await fetch('/status');document.getElementById('status').textContent=await r.text();}}
poll();setInterval(poll,5000);</script></body></html>"""


def build_app(push_python: str):
    from fastapi import FastAPI, Form, Request
    from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse

    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def index(config: str | None = None, message: str = ""):
        paths = _configs()
        path = next((p for p in paths if p.name == config), paths[0] if paths else None)
        if path is None:
            return HTMLResponse(f"No configs in {CONFIG_DIR}")
        return HTMLResponse(_page(path, message))

    @app.post("/save")
    async def save(request: Request, config: str = Form(...), action: str = Form("save"), save_as: str = Form("")):
        form = await request.form()
        src = CONFIG_DIR / Path(config).name
        dst = CONFIG_DIR / Path(save_as).name if save_as.strip() else src
        if dst.suffix != ".yaml":
            dst = dst.with_suffix(".yaml")
        values = {}
        for k, _, kind in SETTINGS:
            v = form.get(k)
            if v is not None and v != "":
                values[k] = int(v) if kind == "int" else float(v) if kind == "float" else str(v)
        if "output_root" in values:
            values["output_root"] = to_container_path(values["output_root"])
        note = ""
        total = str(form.get("total_episodes", "")).strip()
        if total and total != str(form.get("total_shown", "")).strip():  # the total was edited: it sets the split
            try:
                total = int(total)
            except ValueError:
                return RedirectResponse(f"/?config={src.name}&message=Total episodes must be a whole number, "
                                        f"not saved", 303)
            import yaml

            fraction = values.get("validation_fraction",
                                  (yaml.safe_load(src.read_text()) or {}).get("validation_fraction", 0.1))
            values["episodes"] = dg.episodes_for_total(total, fraction)
            n_val = round(values["episodes"] * fraction)
            note = (f" (total {total}: {values['episodes']} training + {n_val} validation"
                    + ("" if values["episodes"] + n_val == total else f" = {values['episodes'] + n_val}, the nearest "
                       f"total this validation fraction allows") + ")")
        values["upload_to_hf"] = "upload_to_hf" in form
        values["private"] = "private" in form
        text = dg.toggle_rows(dg.set_settings(src.read_text(), values), set(form.getlist("task")))
        dst.write_text(text)
        try:
            dg.RunConfig.load(dst)
        except Exception as e:  # noqa: BLE001 (shown on the page)
            return RedirectResponse(f"/?config={dst.name}&message=Saved, but the config is not valid, not started: "
                                    f"{e}", 303)
        if action != "start":
            return RedirectResponse(f"/?config={dst.name}&message=Saved {dst.name}{note}", 303)
        if _running():
            return RedirectResponse(f"/?config={dst.name}&message=A generation is already running", 303)
        rel = dst.relative_to(REPO / "source")
        cfg = dg.RunConfig.load(dst)
        log = f"{CONTAINER_REPO}/{cfg.output_root}/datagen_{cfg.run_name}.log"
        cmd = ["docker", "exec", "-d", "-e", f"SIM2REAL_CODE_VERSION={_code_version()}",
               "-e", f"PYTHONPATH={CONTAINER_REPO}/source", "-w", f"{CONTAINER_REPO}/source", CONTAINER, "bash", "-c",
               # a restart resumes the run: keep the earlier main log next to the new one
               f"[ -f {log} ] && mv {log} {log[:-4]}.$(date -r {log} +%Y%m%d_%H%M%S).log; "
               f"/usr/local/bin/python -m sim_to_real_so101.scripts.generate_dataset --config {rel} > {log} 2>&1"]
        subprocess.run(["docker", "exec", CONTAINER, "mkdir", "-p", f"{CONTAINER_REPO}/{cfg.output_root}"], check=False)
        started = subprocess.run(cmd, capture_output=True, text=True)
        if started.returncode != 0:
            return RedirectResponse(f"/?config={dst.name}&message=Not started: docker exec failed: "
                                    f"{(started.stderr or started.stdout).strip()[:300]}", 303)
        STATE.update(run=cfg, push=None, push_log="")
        return RedirectResponse(f"/?config={dst.name}&message=Started {cfg.run_name}{note}", 303)

    @app.get("/status", response_class=PlainTextResponse)
    def status():
        cfg = STATE["run"]
        if cfg is None:
            return "No run started from this page yet." + (" (A generation is running in the container.)" if _running() else "")
        out_dir = REPO / cfg.output_root
        lines = []
        main_log = out_dir / f"datagen_{cfg.run_name}.log"
        if main_log.exists():
            lines += [ln for ln in main_log.read_text(errors="replace").splitlines() if "[DATAGEN]" in ln]
        for split in ("train", "val"):
            # the newest of <run>_<split>.log and its .retryN.log (a split resumed after a sim crash)
            logs = sorted(out_dir.glob(f"{cfg.run_name}_{split}.*log"), key=lambda f: f.stat().st_mtime)
            logs = [f for f in logs if f.name == f"{cfg.run_name}_{split}.log" or ".retry" in f.name]
            if logs:
                log = logs[-1]
                tail = [ln for ln in log.read_text(errors="replace").splitlines() if "plan:" in ln or "[PLAN]" in ln]
                if tail:
                    lines.append(f"{split}: {tail[-1][-300:]}")
        running = _running()
        if not running and not main_log.exists():
            lines.append(f"No log at {main_log}: the run did not start (check the container: docker ps).")
        done = any("ALL CHECKS PASS" in ln or "SOME CHECKS FAILED" in ln for ln in lines)
        if done and cfg.upload_to_hf and STATE["push"] is None and any("ALL CHECKS PASS" in ln for ln in lines):
            STATE["push"] = threading.Thread(target=_push, args=(cfg, push_python), daemon=True)
            STATE["push"].start()
        lines.append("running" if running else ("finished" if done else "not running"))
        if STATE["push_log"]:
            lines += ["", "push:", STATE["push_log"][-2000:]]
        return "\n".join(lines)

    return app


def _push(cfg, push_python: str):
    root = f"{CONTAINER_REPO}/{cfg.output_root}"
    subprocess.run(["docker", "exec", CONTAINER, "chown", "-R", f"{_uid()}:{_gid()}", f"{root}/{cfg.run_name}",
                    f"{root}/{cfg.run_name}_val"], check=False)
    cmd = [push_python, str(REPO / "source/sim_to_real_so101/scripts/datagen_push.py"), "--root",
           str(REPO / cfg.output_root / cfg.run_name), "--push"] + (["--private"] if cfg.private else [])
    out = subprocess.run(cmd, capture_output=True, text=True)
    STATE["push_log"] = out.stdout + out.stderr


def _uid():
    import os

    return os.getuid()


def _gid():
    import os

    return os.getgid()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--push-python", default=sys.executable,
                    help="Python with LeRobot, huggingface_hub and matplotlib, for datagen_push.py")
    args = ap.parse_args()
    import uvicorn

    uvicorn.run(build_app(args.push_python), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
