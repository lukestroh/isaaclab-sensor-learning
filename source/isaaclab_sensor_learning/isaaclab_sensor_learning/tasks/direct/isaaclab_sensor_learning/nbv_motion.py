"""
Realistic NBV arm motion, shared by the Newton and PhysX envs (``newton/env.py``, ``physx/env.py``).

``NBVMotionMixin`` replaces ``SensorLearningEnv``'s evaluate-phase motion (plain DLS DiffIK, targets sent unfiltered):

1. joint target filter (``_filter_position_targets``): velocity-limited, clamped to the joint limits;
2. limit-aware DiffIK (the user's ``controllers/limit_aware_ik.py``);
3. stuck fallback: a goal without progress (or not reached by a deadline) gets a joint-space move to the joint solution
   it was captured at, then hands back to DiffIK.

Use it first in the bases (``class Env(NBVMotionMixin, SensorLearningEnv)``) and call ``_init_nbv_motion()`` after
``super().__init__``. Diagnostics: ``SL_FALLBACK_LOG=<path.json>`` writes one record per fallback move on ``close()``.
"""
import json
import math
import os

import torch

import isaaclab.utils.math as math_utils

from isaaclab_sensor_learning.controllers.limit_aware_ik import LimitAwareIK


class NBVMotionMixin:
    STUCK_WINDOW_S = 1.0  # no progress for this long -> joint-space fallback
    GOAL_DEADLINE_S = 5.0  # ... or not reached this long after assignment (creeping; normal travel on Newton: median
    # 0.75 s, p90 ~1.45 s). Half the goal timeout (TerminationConfig.goal_timeout_s = 10 s): 2.5 s of a 5 s timeout
    # left fallback moves too little time (39 of 45 failures were still moving, 96% of the way, when cut off)
    HANDBACK_DIST = 0.05  # [rad / m] a fallback move hands back to DiffIK when every joint is this close to its target
    PROGRESS_POS_M = 1e-3  # progress: the position error improved by at least this much ...
    PROGRESS_ROT_RAD = math.radians(0.3)  # ... or the orientation error by at least this much
    MAX_TARGET_LAG_STEPS = 10  # re-anchor a joint's target to its position when it lags further than this many steps

    def _init_nbv_motion(self) -> None:
        """Set up the motion model; call after ``SensorLearningEnv.__init__`` (needs the robot and the IK controller)."""
        self._filter_position_targets()
        # limit-aware IK (created in reset_nbv_motion): a joint at its limit that a step would push further is locked
        # (its Jacobian column zeroed) and the step re-solved, so the other joints carry the motion
        # diagnostics (cumulative over the run, S baseline and NBV alike; printed on close)
        self.n_joint_space_fallbacks = 0
        self.n_goal_hints = 0
        self.n_fallbacks_completed = 0  # fallback moves handed back to DiffIK
        self._fallback_log_path = os.environ.get("SL_FALLBACK_LOG")
        self._fallback_records: list[dict] = []
        self._fallback_active: dict[int, dict] = {}
        self.reset_nbv_motion()
        return

    def reset_nbv_motion(self) -> None:
        """
        Forget every goal: per-env goal, IK locks, joint hint, fallback mode and progress timers, and the target
        filter's previous target (the next command starts from the measured joint positions). Called on init and
        between the S baseline and NBV, so NBV starts as it does without the baseline. The diagnostic counters stay.

        The state is rebuilt as new, ordinary tensors (never inference tensors, whatever mode the caller is in): the
        loops replace some of it inside ``torch.inference_mode``, and inference tensors cannot be modified outside it.
        """
        n_joints = len(self.robot_entity_cfg.joint_ids)
        with torch.inference_mode(False):
            self.limit_aware_ik = LimitAwareIK(
                ik_controller=self.ik_controller, num_envs=self.num_envs, num_joints=n_joints, device=self.device
            )
            self._ik_goal = torch.full((self.num_envs, self.actions.shape[1]), float("nan"), device=self.device)
            # stuck fallback (see _apply_action): the goal's captured joint solution, and per-env progress tracking
            self._goal_joint_hint = torch.full((self.num_envs, n_joints), float("nan"), device=self.device)
            self._hint_goal = torch.full((self.num_envs, self.actions.shape[1]), float("nan"), device=self.device)
            self._joint_mode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._best_pos_err = torch.full((self.num_envs,), float("inf"), device=self.device)
            self._best_rot_err = torch.full((self.num_envs,), float("inf"), device=self.device)
            self._since_progress_s = torch.zeros(self.num_envs, device=self.device)
            self._handed_back = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._goal_elapsed_s = torch.zeros(self.num_envs, device=self.device)
            self._fallback_done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._prev_joint_target = None
        return

    # --- goals ----------------------------------------------------------------------------------------------------

    def set_goal_joint_hint(self, env_id: int, joint_state, goal_action: torch.Tensor) -> None:
        """
        The joint solution a goal was captured at (``evaluate_rig.py``'s ``assign_goals`` calls this when it assigns
        the goal). ``goal_action`` is that goal (the action row it will send): the env's own ``actions`` only take the
        new goal at the next ``step``, so the hint is tied to the goal explicitly. Used only by the stuck fallback.
        """
        self._goal_joint_hint[env_id] = torch.as_tensor(joint_state, dtype=torch.float32, device=self.device)
        self._hint_goal[env_id] = torch.as_tensor(goal_action, dtype=torch.float32, device=self.device)
        self.n_goal_hints += 1
        return

    def _closest_equivalent(self, hint: torch.Tensor, q: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
        """Per revolute joint, the 2 pi-equivalent of ``hint`` closest to ``q`` that is within the joint's limits (same
        EEF pose, least travel). Joints whose range is under 2 pi (the slider, the elbow) keep ``hint``."""
        wraps = (limits[..., 1] - limits[..., 0]) > 2 * math.pi + 1e-3
        best = hint.clone()
        for k in (-1.0, 1.0):
            cand = hint + k * 2 * math.pi
            ok = wraps & (cand >= limits[..., 0]) & (cand <= limits[..., 1]) & ((cand - q).abs() < (best - q).abs())
            best = torch.where(ok, cand, best)
        return best

    # --- control --------------------------------------------------------------------------------------------------

    def update_sim_state(self, new_state: str):
        super().update_sim_state(new_state)
        self._prev_joint_target = None  # the next target filter call starts from the measured joint positions
        return

    def _apply_action(self) -> None:
        """
        ``SensorLearningEnv._apply_action`` with a limit-aware IK step and the stuck fallback in the evaluate phase.

        Plain DLS IK is limit-unaware: at full scale on Newton, 84% of goal timeouts had the slider at its limit with
        DiffIK still pushing it, and the remaining joints never took over the motion. Locks are reset for an env when
        its goal changes (``LimitAwareIK.reset``: per new target, not per step).
        """
        if self.sim_state != "evaluate":
            super()._apply_action()
            return
        new_goal = (self.actions != self._ik_goal).any(dim=1)
        if self._fallback_log_path and self._fallback_active and bool(new_goal.any()):
            q_now = self.robot.data.joint_pos.torch[:, self.robot_entity_cfg.joint_ids]
            qd_now = self.robot.data.joint_vel.torch[:, self.robot_entity_cfg.joint_ids]
            for env_id in torch.nonzero(new_goal).squeeze(-1).tolist():
                rec = self._fallback_active.pop(env_id, None)
                if rec is not None:
                    self._finish_fallback_record(rec, "aborted (goal changed)", q_now[env_id], qd_now[env_id])
        if bool(new_goal.any()):
            self.limit_aware_ik.reset(env_ids=torch.nonzero(new_goal).squeeze(-1))
            self._ik_goal[new_goal] = self.actions[new_goal]
            self._joint_mode[new_goal] = False
            self._best_pos_err[new_goal] = float("inf")
            self._best_rot_err[new_goal] = float("inf")
            self._since_progress_s[new_goal] = 0.0
            self._goal_elapsed_s[new_goal] = 0.0
            self._fallback_done[new_goal] = False
            self._handed_back[new_goal] = False
        self.ik_controller.reset()
        self.ik_controller.set_command(self.actions)

        joint_ids = self.robot_entity_cfg.joint_ids
        eef_jacobi_idx = self.robot_entity_cfg.body_ids[0] - (1 if self.robot.is_fixed_base else 0)
        jacobi_joint_ids = [j + self.robot.num_base_dofs for j in joint_ids]
        jacobians = self.robot.data.body_link_jacobian_w.torch[:, eef_jacobi_idx, :, jacobi_joint_ids]
        eef_pose_w = self.robot.data.body_pose_w.torch[:, self.robot_entity_cfg.body_ids[0]]
        root_pose_w = self.robot.data.root_pose_w.torch
        joint_pos = self.robot.data.joint_pos.torch[:, joint_ids]
        eef_pos_b, eef_quat_b = math_utils.subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], eef_pose_w[:, 0:3], eef_pose_w[:, 3:7]
        )
        joint_limits = self.robot.data.joint_pos_limits.torch[:, joint_ids]
        joint_pos_des = self.limit_aware_ik.solve(eef_pos_b, eef_quat_b, jacobians, joint_pos, joint_limits)

        # stuck fallback: an env whose goal error has not improved for STUCK_WINDOW_S switches to a joint-space move to
        # the goal's captured joint solution (Cartesian DiffIK cannot change IK branch, e.g. unwind a wrist; the capture
        # proves the goal reachable). Only with a hint that belongs to this goal (not for hold poses).
        pos_err, rot_err = math_utils.compute_pose_error(
            eef_pos_b, eef_quat_b, self.actions[:, 0:3], self.actions[:, 3:7], rot_error_type="axis_angle"
        )
        pos_err, rot_err = pos_err.norm(dim=-1), rot_err.norm(dim=-1)
        progressed = (pos_err < self._best_pos_err - self.PROGRESS_POS_M) | (
            rot_err < self._best_rot_err - self.PROGRESS_ROT_RAD
        )
        self._best_pos_err = torch.where(progressed, pos_err, self._best_pos_err)
        self._best_rot_err = torch.where(progressed, rot_err, self._best_rot_err)
        self._since_progress_s = torch.where(progressed, torch.zeros_like(pos_err), self._since_progress_s + self.physics_dt)
        has_hint = (self._hint_goal == self.actions).all(dim=1) & ~torch.isnan(self._goal_joint_hint).any(dim=1)
        self._goal_elapsed_s += self.physics_dt
        # after a handback only a genuine stall re-triggers (no ping-pong on the already passed deadline)
        stuck = (self._since_progress_s > self.STUCK_WINDOW_S) | (
            (self._goal_elapsed_s > self.GOAL_DEADLINE_S) & ~self._handed_back
        )
        newly_stuck = has_hint & ~self._joint_mode & stuck
        if bool(newly_stuck.any()):
            self.n_joint_space_fallbacks += int(newly_stuck.sum())
            self._joint_mode |= newly_stuck
        if bool(self._joint_mode.any()):
            joint_target = self._closest_equivalent(self._goal_joint_hint, joint_pos, joint_limits)
            # hand back to DiffIK when close: the arm is now on the goal's IK branch, and DiffIK corrects the remaining
            # Cartesian error that a joint-space target cannot see (PD residual vs the 3 mm / 0.5 deg goal tolerance)
            done = self._joint_mode & ((joint_pos - joint_target).abs() < self.HANDBACK_DIST).all(dim=1)
            joint_pos_des = torch.where((self._joint_mode & ~done)[:, None], joint_target, joint_pos_des)
            self.n_fallbacks_completed += int(done.sum())
            self._fallback_done |= done
            if self._fallback_log_path:
                self._log_fallback_step(newly_stuck, done, joint_pos, joint_target, joint_limits, stuck_by_deadline=(
                    self._goal_elapsed_s > self.GOAL_DEADLINE_S) & ~(self._since_progress_s > self.STUCK_WINDOW_S))
            if bool(done.any()):  # back to (limit-aware) DiffIK, with fresh locks and progress tracking
                self._joint_mode &= ~done
                self._handed_back |= done
                self.limit_aware_ik.reset(env_ids=torch.nonzero(done).squeeze(-1))
                self._best_pos_err[done] = float("inf")
                self._best_rot_err[done] = float("inf")
                self._since_progress_s[done] = 0.0
        self.robot.set_joint_position_target_index(target=joint_pos_des, joint_ids=joint_ids)
        self.scene.write_data_to_sim()
        return

    def _filter_position_targets(self) -> None:
        """
        Make every joint position target realistic before it reaches the actuators, as a robot controller does:

        1. velocity limit: a joint's target moves at most ``joint_vel_limits * physics_dt`` per step from the previous
           target (a speed-limited trajectory the PD drive follows). MuJoCo-Warp has no joint velocity limits (joints
           ran at up to 4x their limit); on PhysX it keeps stiff drives from asking for steps the joint cannot take. A
           target is re-anchored to the joint's measured position when the joint lags more than
           ``MAX_TARGET_LAG_STEPS`` steps behind it, so it cannot wind up ahead of a joint that cannot follow;
        2. joint limits: the target is clamped to the joint's limits. DiffIK can command joints past them (the slider
           past 0.4 m); Newton's limits are constraints of finite stiffness, which a drive pushing past them overruns.

        Implemented by wrapping the robot's ``set_joint_position_target_index``, which the IK action uses.
        """
        robot = self.robot
        set_target = robot.set_joint_position_target_index
        limits = robot.data.joint_pos_limits.torch  # (num_envs, num_joints, 2): lower, upper
        vel_limits = robot.data.joint_vel_limits.torch  # (num_envs, num_joints)
        dt = self.physics_dt
        all_envs = torch.arange(limits.shape[0], device=limits.device)
        all_joints = torch.arange(limits.shape[1], device=limits.device)
        self._prev_joint_target = None

        def filtered(*, target, joint_ids=None, env_ids=None, full_data=False, **kwargs):
            q = robot.data.joint_pos.torch
            if self._prev_joint_target is None:
                self._prev_joint_target = q.clone()
            rows = all_envs if full_data or env_ids is None else torch.as_tensor(env_ids, device=q.device)
            cols = all_joints if full_data or joint_ids is None else torch.as_tensor(joint_ids, device=q.device)
            r, c = rows[:, None], cols[None, :]
            target = torch.as_tensor(target, device=q.device, dtype=q.dtype)
            max_step = vel_limits[r, c] * dt
            prev = self._prev_joint_target[r, c]
            prev = torch.where((prev - q[r, c]).abs() > self.MAX_TARGET_LAG_STEPS * max_step, q[r, c], prev)
            target = torch.minimum(torch.maximum(target, prev - max_step), prev + max_step)
            target = torch.minimum(torch.maximum(target, limits[r, c, 0]), limits[r, c, 1])
            self._prev_joint_target[r, c] = target
            return set_target(target=target, joint_ids=joint_ids, env_ids=env_ids, full_data=full_data, **kwargs)

        robot.set_joint_position_target_index = filtered
        return

    # --- diagnostics ----------------------------------------------------------------------------------------------

    def _log_fallback_step(self, newly_stuck, done, joint_pos, joint_target, joint_limits, stuck_by_deadline) -> None:
        """Diagnostics only: start / update / complete the per-fallback records (no effect on behavior)."""
        joint_ids = self.robot_entity_cfg.joint_ids
        dist = (joint_pos - joint_target).abs()
        tau = self.robot.data.computed_torque.torch[:, joint_ids].abs()
        tau_lim = self.robot.data.joint_effort_limits.torch[:, joint_ids].abs()
        at_limit = (joint_pos <= joint_limits[..., 0] + 1e-3) | (joint_pos >= joint_limits[..., 1] - 1e-3)
        for env_id in torch.nonzero(newly_stuck).squeeze(-1).tolist():
            self._fallback_active[env_id] = {
                "env_id": env_id,
                "trigger": "deadline" if bool(stuck_by_deadline[env_id]) else "no_progress",
                "goal_elapsed_at_start_s": float(self._goal_elapsed_s[env_id]),
                "start_dist": dist[env_id].tolist(),
                "steps": 0, "saturated_steps": [0] * len(joint_ids), "at_limit_steps": [0] * len(joint_ids),
                "best_max_dist": float(dist[env_id].max()), "steps_since_progress": 0, "max_steps_without_progress": 0,
            }  # fmt: skip
        for env_id, rec in list(self._fallback_active.items()):
            rec["steps"] += 1
            for j in range(len(joint_ids)):
                rec["saturated_steps"][j] += int(tau[env_id, j] >= 0.98 * tau_lim[env_id, j])
                rec["at_limit_steps"][j] += int(at_limit[env_id, j])
            m = float(dist[env_id].max())
            if m < rec["best_max_dist"] - 0.005:
                rec["best_max_dist"], rec["steps_since_progress"] = m, 0
            else:
                rec["steps_since_progress"] += 1
                rec["max_steps_without_progress"] = max(rec["max_steps_without_progress"], rec["steps_since_progress"])
            if bool(done[env_id]):
                q = self.robot.data.joint_pos.torch[env_id, joint_ids]
                qd = self.robot.data.joint_vel.torch[env_id, joint_ids]
                self._finish_fallback_record(self._fallback_active.pop(env_id), "handed back", q, qd, joint_target[env_id])
        self._last_joint_target = joint_target
        return

    def _finish_fallback_record(self, rec, outcome, q, qd, target=None) -> None:
        target = self._last_joint_target[rec["env_id"]] if target is None else target
        rec.update(outcome=outcome, duration_s=rec["steps"] * self.physics_dt, end_dist=(q - target).abs().tolist(),
                   end_speed=qd.abs().tolist())  # fmt: skip
        self._fallback_records.append(rec)
        return

    def close(self):
        if self._fallback_log_path:
            for rec in self._fallback_active.values():  # still running when the episode ended
                rec.update(outcome="unfinished at episode end", duration_s=rec["steps"] * self.physics_dt)
                self._fallback_records.append(rec)
            with open(self._fallback_log_path, "w") as f:
                json.dump(self._fallback_records, f, indent=1)
            print(f"[INFO]: NBV motion: wrote {len(self._fallback_records)} fallback records to {self._fallback_log_path}")
        print(f"[INFO]: NBV motion: {self.n_goal_hints} goal joint hints received, "
              f"{self.n_joint_space_fallbacks} joint-space fallbacks (stuck goals), "
              f"{self.n_fallbacks_completed} fallback moves handed back to DiffIK")  # fmt: skip
        super().close()
        return
