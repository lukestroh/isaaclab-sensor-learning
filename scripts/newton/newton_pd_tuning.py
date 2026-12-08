#!/usr/bin/env python3
"""
PD tracking test: drive the arm to discrete joint-state targets under real physics, on PhysX or Newton.

For each target (the capture's joint states, in order), the joint position targets are set the way the NBV loop sets
them (``set_joint_position_target_index``) and physics is stepped through ``env.step`` for ``--steps-per-target``
steps. Reports per run: blow-ups (non-finite or |q| > 100), settle time (all joints within tolerance and staying
there), final error and peak overshoot.

Solver, substeps, gains and armature are overridden on a copy of the robot cfg in memory; the robot's original gains
in ``articulations/ag_robot.py`` are never modified.

    python scripts/newton/newton_pd_tuning.py --physics-backend newton --solver mujoco
    python scripts/newton/newton_pd_tuning.py --physics-backend newton --solver featherstone --substeps 8
    python scripts/newton/newton_pd_tuning.py --physics-backend physx
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--physics-backend", choices=["newton", "physx"], default="newton")
parser.add_argument("--solver", choices=["mujoco", "featherstone"], default="mujoco", help="Newton solver.")
parser.add_argument("--substeps", type=int, default=1, help="Newton physics substeps per step.")
parser.add_argument("--stiffness-scale", type=float, default=1.0, help="Multiply every actuator's stiffness.")
parser.add_argument("--damping-scale", type=float, default=1.0, help="Multiply every actuator's damping.")
parser.add_argument("--armature", type=float, default=None, help="Set every actuator's armature [kg m^2].")
parser.add_argument("--effort-scale", type=float, default=1.0, help="Multiply every joint's effort limit.")
parser.add_argument(
    "--joint-gain-scale",
    type=str,
    default="",
    help="Per-actuator stiffness:damping factors on top of the global scales, e.g. 'shoulder_lift=0.1:0.316,elbow=0.1:0.316'.",
)
parser.add_argument("--disable-contacts", action="store_true", help="MuJoCo-Warp: disable contacts.")
parser.add_argument("--num-envs", type=int, default=2)
parser.add_argument("--n-targets", type=int, default=10)
parser.add_argument("--steps-per-target", type=int, default=240, help="Physics steps per target (dt = 1/120 s).")
parser.add_argument("--tol-rad", type=float, default=0.01, help="Settled: every joint within this of its target.")
parser.add_argument(
    "--rig-yaml-path",
    type=str,
    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "rigs", "test_rig0.yaml"),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
simulation_app = AppLauncher(args_cli).app

import copy  # noqa: E402
import traceback  # noqa: E402

import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_sensor_learning.tasks  # noqa: E402, F401
from isaaclab_newton.physics import FeatherstoneSolverCfg, MJWarpSolverCfg, NewtonCfg  # noqa: E402
from isaaclab_sensor_learning import DATA_DIR  # noqa: E402
from isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning import PHYSICS_BACKEND_TASKS  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def make_env():
    task = PHYSICS_BACKEND_TASKS[args_cli.physics_backend]
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs)
    if args_cli.physics_backend == "newton":
        solver = (
            MJWarpSolverCfg(integrator="implicitfast", cone="pyramidal", disable_contacts=args_cli.disable_contacts)
            if args_cli.solver == "mujoco"
            else FeatherstoneSolverCfg()
        )
        env_cfg.sim.physics = NewtonCfg(
            solver_cfg=solver, num_substeps=args_cli.substeps, debug_mode=False, use_cuda_graph=False
        )
    robot_cfg = copy.deepcopy(env_cfg.scene.robot)  # never touch the module-level original
    per_joint = {}
    for item in filter(None, args_cli.joint_gain_scale.split(",")):
        name, factors = item.split("=")
        k, d = factors.split(":")
        per_joint[name.strip()] = (float(k), float(d))
    unknown = set(per_joint) - set(robot_cfg.actuators)
    if unknown:
        raise ValueError(f"--joint-gain-scale: unknown actuators {sorted(unknown)}; have {sorted(robot_cfg.actuators)}")
    for name, actuator in robot_cfg.actuators.items():
        k, d = per_joint.get(name, (1.0, 1.0))
        actuator.stiffness = actuator.stiffness * args_cli.stiffness_scale * k
        actuator.damping = actuator.damping * args_cli.damping_scale * d
        if args_cli.armature is not None:
            actuator.armature = args_cli.armature
        if args_cli.effort_scale != 1.0:
            # joints without an explicit limit use the USD's (UR10e: 330 / 150 / 54 N m); scale those explicitly
            usd_effort = {"linear_slider": 87.0, "shoulder_pan": 330.0, "shoulder_lift": 330.0, "elbow": 150.0,
                          "wrist_1": 54.0, "wrist_2": 54.0, "wrist_3": 54.0}  # fmt: skip
            name = next(k for k in usd_effort if k in str(actuator.joint_names_expr[0]))
            actuator.effort_limit_sim = (actuator.effort_limit_sim or usd_effort[name]) * args_cli.effort_scale
    env_cfg.scene.robot = robot_cfg
    gains = {n: (a.stiffness, a.damping, a.armature) for n, a in robot_cfg.actuators.items()}
    return gym.make(task, cfg=env_cfg, rig_yaml_path=args_cli.rig_yaml_path), gains


def main():
    env, gains = make_env()
    env.reset()
    u = env.unwrapped
    robot, device, n_envs = u.robot, u.device, u.num_envs
    joint_ids = u.robot_entity_cfg.joint_ids
    label = args_cli.physics_backend
    label += f"/{args_cli.solver} substeps={args_cli.substeps}" if args_cli.physics_backend == "newton" else ""
    label += "".join(f" {k}={v}" for k, v in (("stiffness x", args_cli.stiffness_scale), ("damping x", args_cli.damping_scale),
                                               ("effort x", args_cli.effort_scale)) if v != 1.0)  # fmt: skip
    label += " no-contacts" if args_cli.disable_contacts else ""
    label += f" joints[{args_cli.joint_gain_scale}]" if args_cli.joint_gain_scale else ""
    print(f"[PD]: {label}, gains (stiffness, damping, armature): {gains}")
    masses = robot.data.body_mass.torch[0].cpu().numpy() if hasattr(robot.data.body_mass, "torch") else robot.data.body_mass[0]
    print(f"[PD]: body masses [kg]: {dict(zip(robot.body_names, np.round(np.asarray(masses).reshape(-1), 3).tolist()))}")

    with h5py.File(os.path.join(DATA_DIR, "joint_states/joint_states.h5"), "r") as f:
        targets = f["joint_states"][: args_cli.n_targets]
    tol = torch.full((len(joint_ids),), args_cli.tol_rad, device=device)
    tol[0] = args_cli.tol_rad / 2  # the slider is prismatic [m]
    dt = u.physics_dt * u.cfg.decimation

    blown, settle_s, final_err, overshoot = False, [], [], []
    effort_limits = robot.data.joint_effort_limits.torch[:, joint_ids].abs()
    saturated_steps, moving_steps = torch.zeros(len(joint_ids), device=device), 0
    for k, target in enumerate(targets):
        tgt = torch.tensor(target, dtype=torch.float32, device=device).repeat(n_envs, 1)
        start = robot.data.joint_pos.torch[:, joint_ids].clone()
        robot.set_joint_position_target_index(target=tgt, joint_ids=joint_ids)
        settled_at, peak = None, torch.zeros(n_envs, len(joint_ids), device=device)
        for step in range(args_cli.steps_per_target):
            robot.set_joint_position_target_index(target=tgt, joint_ids=joint_ids)  # as the NBV loop, every step
            env.step(torch.zeros_like(u.actions))  # sim_state "capture": the env applies no action of its own
            q = robot.data.joint_pos.torch[:, joint_ids]
            if not torch.isfinite(q).all() or q.abs().max() > 100:
                blown = True
                print(f"[PD]: target {k}: BLEW UP at step {step} (|q| max {q.abs().max().item():.1f})")
                break
            err = (q - tgt).abs()
            if not (err <= tol).all():  # still moving: does the PD drive ask for at least its torque limit?
                tau = robot.data.computed_torque.torch[:, joint_ids].abs()
                saturated_steps += (tau >= 0.98 * effort_limits).float().mean(dim=0)
                moving_steps += 1
            # overshoot: travel past the target, in the direction of the move
            direction = torch.sign(tgt - start)
            peak = torch.maximum(peak, (q - tgt) * direction)
            within = (err <= tol).all()
            if within and settled_at is None:
                settled_at = step
            elif not within:
                settled_at = None
        if blown:
            break
        settle_s.append(np.nan if settled_at is None else (settled_at + 1) * dt)
        final_err.append(err.max(dim=0).values.cpu().numpy())
        overshoot.append(peak.max(dim=0).values.clamp(min=0).cpu().numpy())

    if blown:
        print(f"[PD]: RESULT {label}: unstable")
    else:
        final_err, overshoot = np.stack(final_err), np.stack(overshoot)
        n_settled = int(np.sum(~np.isnan(settle_s)))
        print(f"[PD]: RESULT {label}: settled {n_settled}/{len(settle_s)} targets within {args_cli.steps_per_target * dt:.1f} s; "
              f"settle time median {np.nanmedian(settle_s) if n_settled else float('nan'):.2f} s, max {np.nanmax(settle_s) if n_settled else float('nan'):.2f} s")  # fmt: skip
        print(f"[PD]:   final |error| per joint, max over targets: {np.round(final_err.max(0), 4).tolist()}")
        print(f"[PD]:   overshoot per joint, max over targets:     {np.round(overshoot.max(0), 4).tolist()}")
        if moving_steps:
            print(f"[PD]:   torque-saturated share of moving steps per joint: "
                  f"{np.round(100 * (saturated_steps / moving_steps).cpu().numpy(), 1).tolist()} %")  # fmt: skip
    env.close()
    return


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close(exit_code=exit_code)
    sys.exit(exit_code)
