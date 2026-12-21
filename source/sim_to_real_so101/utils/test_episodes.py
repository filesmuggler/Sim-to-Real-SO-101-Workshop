# SPDX-License-Identifier: Apache-2.0
"""Closed-loop test episodes of a dataset config, for scripts/lerobot_eval.py --test_plan.

The test matches the training data's distribution: scenes from the config's test seed range
(``seed + seed_offsets["test"] + i``, never used for demos), 3, 2 and 1 vials on the table in the config's
``vials_on_table`` shares (the other vials start standing in the rack), and the config's task rows in the shares
the generator would give them. Each episode names its target vial with the row's instruction, like the training
data. Success is the named vial standing in the rack; "any vial" counts a wrong vial placed too. Vials that
started in the rack never count.

Order of calls in the eval loop: :meth:`TestEpisodes.prepare` before the first reset; :meth:`begin` once the scene
has settled, before the policy's first query; :meth:`step` after every env step that didn't end the episode;
:meth:`end` when the episode ends. The next scene's seed and vial count are set as soon as an episode begins, so
an automatic reset after a time-out starts the right scene.
"""

from __future__ import annotations

from sim_to_real_so101.utils.datagen import MATRIX, RunConfig, TestPlan


class TestEpisodes:
    CONFIRM_STEPS = 25  # a vial must stand in the rack this many env steps in a row to count as placed
    LIFT_M = 0.03  # a vial counts as lifted once its root is this much above where it started
    MAX_SKIPS_IN_A_ROW = 50  # scenes in a row that can't serve the plan: something is wrong, stop

    def __init__(self, env, cfg: RunConfig, episodes: int):
        from sim_to_real_so101.utils.vial_pick_place import PickPlaceCfg, VialPickPlaceController

        self.u = env.unwrapped
        self.cfg = cfg
        self.plan = TestPlan(cfg, episodes)
        # used as a sensor only: scene snapshot for the target choice, vial poses and rack membership
        self.ctrl = VialPickPlaceController(env, cfg=PickPlaceCfg(verbose=False), env_id=0)
        self.n_vials = len(self.ctrl.vial_names)
        self.scene_i = 0
        self.next = None  # (scene seed, vials on the table) of the scene the next reset starts
        self.cur = None  # the running episode's plan fields
        self._skips_in_row = 0

    @property
    def total(self) -> int:
        return self.plan.total

    def prepare(self) -> None:
        """Set the seed and the vials in the rack of the scene the next reset starts."""
        c = self.plan.next_count() or max(self.plan.count_quota)
        seed = self.plan.first_seed + self.scene_i
        self.scene_i += 1
        self.next = (seed, c)
        self.u.scene_seeds = {0: seed}
        self.u.vials_in_rack = {0: self.n_vials - c}

    def begin(self) -> dict | None:
        """The episode's plan fields (target, instruction, ...) for the settled scene, or None if the scene can't
        serve the plan: it is skipped, and the caller resets the env to start the next one."""
        seed, c = self.next
        self.ctrl.reset(scene_seed=seed)
        choice = self.plan.choose(self.ctrl, c)
        if isinstance(choice, str):
            self.plan.skipped.append({"scene_seed": seed, "vials_on_table": c, "why": choice})
            print(f"[TEST] scene {seed} skipped: {choice}", flush=True)
            self._skips_in_row += 1
            if self._skips_in_row > self.MAX_SKIPS_IN_A_ROW:
                raise SystemExit(f"[TEST] {self._skips_in_row} scenes in a row couldn't serve the plan (last: {choice})."
                                 f" Does the task reset the vials with reset_vials_rack_random_layout (a DR task)?")
            self.prepare()
            return None
        self._skips_in_row = 0
        vial, request = choice
        rid = request["task_id"]
        self.cur = {
            "split": "test", "scene_seed": seed, "vials_on_table": c, "vials_in_rack_at_start": self.n_vials - c,
            "task_id": rid, "ref_type": request["ref_type"], "target": vial,
            "target_cap": request.get("target_cap"), "target_side": request.get("target_side"),
            "instruction": MATRIX[rid]["instruction"],
        }
        self._on_table = [n for n in self.ctrl.vial_names if not self.ctrl._in_rack(n)]
        self._z0 = {n: self._z(n) for n in self._on_table}
        self._streak = dict.fromkeys(self._on_table, 0)
        self._first_lifted = None
        self._placed = None
        print(f"[TEST] scene {seed}: {c} vial(s) on the table, target {vial} ({request.get('target_cap')} cap), "
              f"\"{self.cur['instruction']}\"", flush=True)
        self.prepare()  # the next reset, also an automatic one after a time-out, starts the next scene
        return self.cur

    def step(self) -> bool:
        """Track the first lifted vial and whether a vial is placed. True: a vial is placed, the episode ends."""
        if self.cur is None:
            return False
        for n in self._on_table:
            if self._first_lifted is None and self._z(n) > self._z0[n] + self.LIFT_M:
                self._first_lifted = n
            self._streak[n] = self._streak[n] + 1 if self.ctrl._in_rack(n) else 0
            if self._placed is None and self._streak[n] >= self.CONFIRM_STEPS:
                self._placed = n
        return self._placed is not None

    def end(self, counted: bool = True) -> dict:
        """The episode's result fields for eval_results.jsonl; ``counted=False`` for an episode that was dropped."""
        if self.cur is None:
            return {}
        res = {**self.cur, "first_lifted": self._first_lifted, "placed": self._placed,
               "success": self._placed == self.cur["target"], "success_any": self._placed is not None}
        self.plan.on_episode_end(0, self.cur["target"], saved=counted, instruction=self.cur["instruction"])
        self.cur = None
        return res

    def report(self) -> dict:
        return {"run_name": self.cfg.run_name, "dataset": self.cfg.repo_id, **self.plan.report()}

    def _z(self, name) -> float:
        return float(self.ctrl._vial_T(name)[2, 3])
