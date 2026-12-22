# SPDX-License-Identifier: Apache-2.0
"""Closed-loop episodes of a dataset config, for scripts/lerobot_eval.py --test_plan / --scenes and
scripts/make_scene_manifest.py.

The episodes match the training data's distribution: scenes from the config's test seed range
(``seed + seed_offsets["test"] + i``, never used for demos) or, for choosing a checkpoint, its validation range,
3, 2 and 1 vials on the table in the config's ``vials_on_table`` shares (the other vials start standing in the
rack), and the config's task rows in the shares the generator would give them. Each episode names its target vial
with the row's instruction, like the training data. Success is the named vial placed: seated cap-up in a slot with
the gripper clear of it for CONFIRM_S without a break; "any vial" counts a wrong vial placed too. Vials that started in the rack never count. A failed episode is labelled with
the deepest phase its target reached (:attr:`TestEpisodes.PHASES`).

Two modes:

- plan (``cfg`` given): the episodes are planned as the run goes; a scene that can't serve the plan is skipped.
- manifest (``manifest`` given, see utils/scene_manifest.py): the episodes of a frozen manifest, in its order. Each
  scene's start state must match the manifest, or the run stops. Runs on any number of envs: each env takes the
  next episode when it is reset (``lerobot_eval.py --scenes --num_envs N``).

Order of calls in the eval loop, per env (``env_id``; plan mode runs env 0 only):

- :meth:`TestEpisodes.prepare` right before the step that resets the env: it sets the scene seed and the vials in
  the rack of the scene that reset starts. In manifest mode it returns False once every episode is assigned.
- :meth:`begin` once the scene has settled, before the policy's first query;
- :meth:`step` after every env step that didn't end the episode;
- :meth:`end` when the episode ends.

Plan mode also sets the next scene as soon as an episode begins, so that the single-env loop's automatic reset
after a time-out starts the right scene.
"""

from __future__ import annotations

from collections import deque

from sim_to_real_so101.utils import scene_manifest
from sim_to_real_so101.utils.datagen import MATRIX, RunConfig, TestPlan
from sim_to_real_so101.utils.eval_stats import PHASES


def configure_env_cfg(env_cfg) -> None:
    """Env config changes every closed-loop episode run needs (and a manifest's replay must share with its writer)."""
    from sim_to_real_so101.mdp.resets import seed_scenes_first

    seed_scenes_first(env_cfg.events)  # each scene's reset draws from its own seed
    if getattr(env_cfg.terminations, "success", None) is not None:
        # it fires on any vial that ends up in the rack, also one that started there and was brushed;
        # TestEpisodes ends the episode instead, when a vial that started on the table is placed
        env_cfg.terminations.success = None


class TestEpisodes:
    # placed: seated (VialPickPlaceController._in_rack) cap-up, neither gripper finger touching it, this long in a row
    CONFIRM_S = 1.0
    CAP_UP = 0.9  # cap-up: the vial's axis (root to cap) has at least this z component
    CLEAR_N = 0.1  # the gripper is clear of a vial when its contact force with the fixed finger and the jaw is below
    CONTACT_SENSORS = ("contact_gripper", "contact_grasp")  # fixed finger, jaw; filtered on vial_1..3 in that order
    LIFT_M = 0.03  # a vial counts as lifted once its root is this much above where it started
    # the deepest phase a vial that started on the table reached, in order: never lifted; lifted; held over the rack
    # (centre inside its footprint); in a slot (centre below the rack's top); seated at some step (either way up,
    # held or not) but never placed; placed (the success test)
    PHASES = PHASES
    MAX_SKIPS_IN_A_ROW = 50  # scenes in a row that can't serve the plan: something is wrong, stop
    PLAN_FIELDS = ("split", "scene_seed", "vials_on_table", "vials_in_rack_at_start", "task_id", "ref_type", "target",
                   "target_cap", "target_side", "instruction")

    def __init__(self, env, cfg: RunConfig | None = None, episodes: int | None = None, split: str = "test",
                 manifest: dict | None = None, first_scene: int = 0, repeats: int = 1):
        from sim_to_real_so101.utils.vial_pick_place import PickPlaceCfg, VialPickPlaceController

        if (cfg is None) == (manifest is None):
            raise ValueError("give a run config (plan mode) or a scene manifest, not both")
        self.u = env.unwrapped
        self.cfg = cfg
        self.manifest = manifest
        if repeats < 1:
            raise ValueError(f"repeats must be >= 1, not {repeats}")
        self.repeats = repeats
        # manifest mode: every episode `repeats` times in a row (a sampling policy gives each repeat its own rollout)
        self.episodes = [] if manifest is None else [(ep, r) for ep in manifest["episodes"] for r in range(repeats)]
        self.plan = TestPlan(cfg, episodes, split=split, first_scene=first_scene) if cfg is not None else None
        n_envs = self.u.num_envs if manifest is not None else 1
        if manifest is None and self.u.num_envs != 1:
            raise ValueError("plan mode runs one env (its scenes are planned one at a time)")
        # used as sensors only, one per env: scene snapshot for the target choice, vial poses and rack membership
        self.ctrls = [VialPickPlaceController(env, cfg=PickPlaceCfg(verbose=False), env_id=i) for i in range(n_envs)]
        self.ctrl = self.ctrls[0]
        self.n_vials = len(self.ctrl.vial_names)
        self.confirm_steps = max(1, round(self.CONFIRM_S / self.u.step_dt))
        self._sensors = None  # looked up at the first step(): a manifest writer that never steps doesn't need them
        self.scene_i = 0  # episodes (manifest) or scenes (plan) handed out so far
        self.redo = deque()  # manifest mode: dropped episodes, run again first
        self.next = {}  # env -> (scene seed, vials on the table, (manifest episode, repeat) or None) of its next reset
        self.ep = {}  # env -> its running episode's tracking state (see begin())
        self.checked = 0  # manifest mode: episodes whose start state matched
        self._skips_in_row = 0

    @property
    def cur(self) -> dict | None:
        """Env 0's running episode's plan fields (plan mode)."""
        e = self.ep.get(0)
        return None if e is None else e["cur"]

    @property
    def total(self) -> int:
        return len(self.episodes) if self.manifest is not None else self.plan.total

    @property
    def first_seed(self) -> int:
        return self.manifest["first_scene_seed"] if self.manifest is not None else self.plan.first_seed

    def prepare(self, env_id: int = 0) -> bool:
        """Set the seed and the vials in the rack of the scene env_id's next reset starts. False: no episode left
        for it (manifest mode)."""
        if self.manifest is not None:
            if self.redo:
                ep = self.redo.popleft()
            elif self.scene_i < len(self.episodes):
                ep = self.episodes[self.scene_i]
                self.scene_i += 1
            else:
                self.next[env_id] = None
                return False
            self.next[env_id] = (ep[0]["scene_seed"], ep[0]["vials_on_table"], ep)
        else:
            c = self.plan.next_count() or max(self.plan.count_quota)
            self.next[env_id] = (self.plan.first_seed + self.scene_i, c, None)
            self.scene_i += 1
        seed, c, _ = self.next[env_id]
        self.u.scene_seeds = {env_id: seed}  # read by the reset of this env only (mdp.resets.reseed_scene)
        self.u.vials_in_rack = {env_id: self.n_vials - c}
        return True

    def begin(self, env_id: int = 0) -> dict | None:
        """The episode's plan fields (target, instruction, ...) and its start state for env_id's settled scene, or
        None if the scene can't serve the plan: it is skipped, and the caller resets the env to start the next one."""
        seed, c, queued = self.next[env_id]
        ctrl = self.ctrls[env_id]
        ctrl.reset(scene_seed=seed)
        start = scene_manifest.start_state(self.u, env_id)
        if queued is not None:
            ep, repeat = queued
            diffs = scene_manifest.compare(ep["start"], start)
            if diffs:
                raise scene_manifest.SceneMismatch(
                    f"[SCENES] episode {ep['episode']} (scene {seed}) doesn't start as in {self.manifest['_file']}: "
                    f"{len(diffs)} difference(s), the eval would not be comparable:\n  " + "\n  ".join(diffs[:40]))
            self.checked += 1
            cur = {k: ep[k] for k in self.PLAN_FIELDS}
            if ep.get("language"):  # a language-grounding trial (utils/language_trials.py)
                cur["language"] = {**ep["language"], "repeat": repeat}
            cur["scene_manifest"] = self.manifest["_sha256"][:12]
            cur["manifest_episode"] = ep["episode"]
            cur["repeat"] = repeat  # with the manifest hash and episode, pairs checkpoints' episodes
        else:
            unseated = scene_manifest.unseated_rack_vials(start)
            choice = (f"rack vial not seated ({', '.join(unseated)} above seated)" if unseated
                      else self.plan.choose(self.ctrl, c))
            if isinstance(choice, str):
                self.plan.skipped.append({"scene_seed": seed, "vials_on_table": c, "why": choice})
                print(f"[TEST] scene {seed} skipped: {choice}", flush=True)
                self._skips_in_row += 1
                if self._skips_in_row > self.MAX_SKIPS_IN_A_ROW:
                    raise SystemExit(f"[TEST] {self._skips_in_row} scenes in a row couldn't serve the plan (last: "
                                     f"{choice}). Does the task reset the vials with reset_vials_rack_random_layout "
                                     f"(a DR task)?")
                self.prepare()
                return None
            self._skips_in_row = 0
            vial, request = choice
            rid = request["task_id"]
            cur = {
                "split": self.plan.split, "scene_seed": seed, "vials_on_table": c,
                "vials_in_rack_at_start": self.n_vials - c, "task_id": rid, "ref_type": request["ref_type"],
                "target": vial, "target_cap": request.get("target_cap"), "target_side": request.get("target_side"),
                "instruction": MATRIX[rid]["instruction"],
            }
        cur["start"] = start
        on_table = [n for n in ctrl.vial_names if not ctrl._in_rack(n)]
        self.ep[env_id] = {
            "cur": cur,
            "queued": queued,  # manifest mode: (episode, repeat), queued again if the episode is dropped
            "on_table": on_table,
            "z0": {n: self._z(env_id, n) for n in on_table},
            "streak": dict.fromkeys(on_table, 0),
            "phase": dict.fromkeys(on_table, 0),  # index into PHASES, the deepest reached so far
            # per vial, how it was seated: cap down, cap up but touched by the gripper, cap up and clear; and the
            # longest cap-up-and-clear run (env steps)
            "seated": {n: {"cap_down": False, "held": False, "released": False, "longest": 0} for n in on_table},
            "first_lifted": None,
            "placed": None,
        }
        sky = next((v for v in start["lights"].values() if v.get("texture")), {})
        tag = f" env{env_id}" if self.u.num_envs > 1 else ""
        print(f"[TEST{tag}] scene {seed}: {c} vial(s) on the table, target {cur['target']} "
              f"({cur.get('target_cap')} cap), \"{cur['instruction']}\"; sky {sky.get('texture')} "
              f"exposure {sky.get('exposure')}" + (" (matches the manifest)" if queued is not None else ""), flush=True)
        if self.manifest is None:
            self.prepare()  # the next reset, also an automatic one after a time-out, starts the next scene
        return cur

    def step(self, env_id: int = 0) -> bool:
        """Track env_id's first lifted vial, each vial's deepest phase and whether a vial is placed. True: a vial is
        placed, the episode ends."""
        e = self.ep.get(env_id)
        if e is None:
            return False
        ctrl = self.ctrls[env_id]
        touched = self._touched(env_id)
        streak = e["streak"]
        for n in e["on_table"]:
            lifted = self._z(env_id, n) > e["z0"][n] + self.LIFT_M
            if e["first_lifted"] is None and lifted:
                e["first_lifted"] = n
            seated = ctrl._in_rack(n)
            ok = False
            if seated:
                st = e["seated"][n]
                if float(ctrl._vial_T(n)[2, 2]) < self.CAP_UP:
                    st["cap_down"] = True
                elif n in touched:
                    st["held"] = True
                else:
                    st["released"] = ok = True
            streak[n] = streak[n] + 1 if ok else 0
            if seated:
                st["longest"] = max(st["longest"], streak[n])
            if e["placed"] is None and streak[n] >= self.confirm_steps:
                e["placed"] = n
            e["phase"][n] = max(e["phase"][n], self._phase_now(env_id, n, lifted, seated))
        return e["placed"] is not None

    def _touched(self, env_id: int = 0) -> set[str]:
        """Vials of env_id the fixed finger or the jaw is in contact with (force above CLEAR_N)."""
        import torch

        from sim_to_real_so101.mdp._compat import _t

        if self._sensors is None:
            missing = [s for s in self.CONTACT_SENSORS if s not in self.u.scene.sensors]
            if missing:
                raise SystemExit(f"[TEST] the task has no contact sensor(s) {missing}: the success test needs to know "
                                 "whether the gripper is clear of the vial (VialsToRackSceneCfg has both)")
            self._sensors = [self.u.scene.sensors[s] for s in self.CONTACT_SENSORS]
        force = sum(torch.linalg.vector_norm(_t(s.data.force_matrix_w)[env_id], dim=-1).sum(dim=0)
                    for s in self._sensors)
        return {n for i, n in enumerate(self.ctrls[env_id].vial_names) if float(force[i]) > self.CLEAR_N}

    def _phase_now(self, env_id, name, lifted, seated) -> int:
        """Index into PHASES of where the vial is now (not the deepest so far)."""
        if self.ep[env_id]["streak"][name] >= self.confirm_steps:
            return 5
        if seated:
            return 4
        from sim_to_real_so101.utils.vial_pick_place import RACK_SIZE, RACK_TOP_Z, VIAL_CENTRE_Z

        ctrl = self.ctrls[env_id]
        V, R = ctrl._vial_T(name), ctrl._rack_T()
        c = R[:3, :3].T @ (V[:3, :3] @ V.new_tensor([0.0, 0.0, VIAL_CENTRE_Z]) + V[:3, 3] - R[:3, 3])
        over = bool((c[0] > 0) & (c[0] < RACK_SIZE) & (c[1] > 0) & (c[1] < RACK_SIZE))
        if over and float(c[2]) < RACK_TOP_Z:
            return 3
        if over and lifted:
            return 2
        return 1 if lifted else 0

    def end(self, env_id: int = 0, counted: bool = True) -> dict:
        """env_id's episode's result fields for eval_results.jsonl; ``counted=False`` for an episode that was dropped
        (manifest mode: it is run again)."""
        e = self.ep.pop(env_id, None)
        if e is None:
            return {}
        cur = e["cur"]
        target = cur["target"]
        # a control trial without a target (empty, generic, absent reference) has no named-vial success
        named = None if target is None else e["placed"] == target
        # the target's deepest phase; without a target (a control trial), the deepest any vial reached
        deepest = max(e["phase"].values(), default=0)
        phase = e["phase"].get(target, 0) if target is not None else deepest
        res = {**cur, "first_lifted": e["first_lifted"], "placed": e["placed"],
               "success": named, "success_any": e["placed"] is not None,
               "phase": self.PHASES[phase], "phase_any": self.PHASES[deepest]}
        if target is not None and self.PHASES[phase] in ("seated", "placed"):  # how the named vial sat in its slot
            st = e["seated"][target]
            res["seated"] = {"cap_down": st["cap_down"], "held": st["held"], "released": st["released"],
                             "longest_clear_s": round(st["longest"] * self.u.step_dt, 3)}
        if self.plan is not None:
            self.plan.on_episode_end(0, target, saved=counted, instruction=cur["instruction"])
        elif not counted:
            self.redo.appendleft(e["queued"])
        return res

    def report(self) -> dict:
        if self.manifest is not None:
            return {**scene_manifest.summary(self.manifest), "checked_episodes": self.checked,
                    "finished": self.checked >= self.total}
        return {"run_name": self.cfg.run_name, "dataset": self.cfg.repo_id, **self.plan.report()}

    def _z(self, env_id, name) -> float:
        return float(self.ctrls[env_id]._vial_T(name)[2, 3])
