#!/usr/bin/env python3
"""
UR10e robot for Newton physics (MuJoCo-Warp solver), derived from ``ag_robot.AG_ROBOT_UR10e_CFG``.

The PD gains are the original ones, unchanged. Only the effort limits differ: x100 the UR10e ratings (slider 87,
shoulders 330, elbow 150, wrists 54 N m). MuJoCo-Warp clamps each actuator's force to its limit, and at the real
ratings the shoulder lift and elbow cannot hold these stiff targets against gravity (0.94 / 0.37 rad final error);
PhysX's implicit drives track the same targets within 0.002 rad, i.e. effectively uncapped. At x100 MuJoCo-Warp
matches PhysX (scripts/newton/newton_pd_tuning.py: 10/10 targets settled, median 0.57 s vs 0.62 s; x1000 is
identical). The originals in ag_robot.py stay the reference for PhysX.

Joint limits are made hard (``newton:limitStiffness = inf``), as PhysX's are. Newton's default is a soft limit spring
(limit ke = 1e4, kd = 10), which the x100 drives overpower: the slider went up to 0.765 m against its 0.4 m limit
(30% of NBV steps beyond it; PhysX never), and DiffIK goals reachable within the limits timed out.
"""
import copy

from isaaclab.sim.spawners.from_files import spawn_from_usd
from isaaclab_newton.sim.schemas import MujocoJointCfg, apply_mujoco_joint
from pxr import Sdf, Usd, UsdPhysics

from isaaclab_sensor_learning.articulations.ag_robot import AG_ROBOT_UR10e_CFG

EFFORT_LIMIT_SCALE = 100.0
UR10E_EFFORT_LIMITS = {  # N m (N for the slider): ag_robot's explicit value, or the robot USD's joint limit
    "linear_slider": 87.0,
    "shoulder_pan": 330.0,
    "shoulder_lift": 330.0,
    "elbow": 150.0,
    "wrist_1": 54.0,
    "wrist_2": 54.0,
    "wrist_3": 54.0,
}

# Variant A (2026-11-03): original gains, effort limits x100. Tracks like PhysX, but the drives can push 8,700 N /
# 33,000 N m into the joint limits, far beyond the real robot's ratings.
AG_ROBOT_UR10e_NEWTON_X100_CFG = copy.deepcopy(AG_ROBOT_UR10e_CFG)
for _name, _actuator in AG_ROBOT_UR10e_NEWTON_X100_CFG.actuators.items():
    _actuator.effort_limit_sim = UR10E_EFFORT_LIMITS[_name] * EFFORT_LIMIT_SCALE

# Variant B (2026-11-04, not the default yet): the real UR10e torque ratings. Shoulder lift and elbow had stiffnesses (220k /
# 300k N m/rad) at which a 1.5 mrad error already asks for the full rating, so the drives saturated (bang-bang) and the
# arm could not track; their stiffness is scaled x0.1 and damping x0.316 (sqrt, keeping the damping ratio). All other
# gains are the originals. Step-target test: 9/10 settled, median 0.57 s, final error <= 0.008 rad. In the NBV loop it
# fails (66 goals, 20 timeouts vs 292 / 0 for variant A): without gravity compensation the arm sags ~3 mm in z, right at
# the goal tolerance, and DiffIK (targets from the current joint positions) never integrates the sag away.
REALISTIC_GAIN_SCALE = {"shoulder_lift": (0.1, 0.316), "elbow": (0.1, 0.316)}  # actuator -> (stiffness, damping)
SLIDER_EFFORT_LIMIT_N = 600.0  # custom slider (the designer allows more than the placeholder 87 N, which saturated on
# 87% of fallback moves); 300+ N removed it as the bottleneck in the 2026-11-04 sweep, 600 N gives margin for long moves
SLIDER_VELOCITY_LIMIT = 0.4  # m/s: the real slider's current limit (hardware allows up to ~0.8)
AG_ROBOT_UR10e_NEWTON_REALISTIC_CFG = copy.deepcopy(AG_ROBOT_UR10e_CFG)
for _name, _actuator in AG_ROBOT_UR10e_NEWTON_REALISTIC_CFG.actuators.items():
    _actuator.effort_limit_sim = UR10E_EFFORT_LIMITS[_name] if _name != "linear_slider" else SLIDER_EFFORT_LIMIT_N
    if _name == "linear_slider":
        _actuator.velocity_limit_sim = SLIDER_VELOCITY_LIMIT
    _k, _d = REALISTIC_GAIN_SCALE.get(_name, (1.0, 1.0))
    _actuator.stiffness = _actuator.stiffness * _k
    _actuator.damping = _actuator.damping * _d

AG_ROBOT_UR10e_NEWTON_CFG = AG_ROBOT_UR10e_NEWTON_REALISTIC_CFG


def _spawn_with_hard_joint_limits(prim_path, cfg, *args, gravity_compensation: bool = False, **kwargs):
    """
    ``spawn_from_usd``, then for every revolute / prismatic joint of the robot:

    - a hard limit for Newton (``newton:limitStiffness = +inf``; Newton's importer maps it to a rigid limit without
      damping);
    - with ``gravity_compensation``: MuJoCo actuator gravity compensation (``mjc:actuatorgravcomp`` on the joint,
      ``mjc:gravcomp = 1`` on its child body, via Isaac Lab's ``apply_mujoco_joint``). The compensation force is
      routed through the actuator, so it counts against the joint's effort limit, as on a real arm whose controller
      adds feedforward gravity torque.
    """
    prim = spawn_from_usd(prim_path, cfg, *args, **kwargs)
    stage = prim.GetStage()
    n_joints = 0
    for joint in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not (joint.IsA(UsdPhysics.RevoluteJoint) or joint.IsA(UsdPhysics.PrismaticJoint)):
            continue
        if joint.IsInstanceProxy():
            raise RuntimeError(f"{joint.GetPath()} is an instance proxy: its joint limit cannot be authored")
        joint.CreateAttribute("newton:limitStiffness", Sdf.ValueTypeNames.Float).Set(float("inf"))
        if gravity_compensation and not apply_mujoco_joint(
            MujocoJointCfg(actuatorgravcomp=True), str(joint.GetPath()), stage
        ):
            raise RuntimeError(f"could not author gravity compensation on {joint.GetPath()}")
        n_joints += 1
    if n_joints == 0:
        raise RuntimeError(f"no revolute / prismatic joints found under {prim.GetPath()}")
    return prim


AG_ROBOT_UR10e_NEWTON_X100_CFG.spawn.func = _spawn_with_hard_joint_limits
def _spawn_with_hard_joint_limits_and_gravity_compensation(prim_path, cfg, *args, **kwargs):
    """``_spawn_with_hard_joint_limits`` with MuJoCo actuator gravity compensation (a named function: spawner cfgs
    are serialized by function name)."""
    return _spawn_with_hard_joint_limits(prim_path, cfg, *args, gravity_compensation=True, **kwargs)


AG_ROBOT_UR10e_NEWTON_REALISTIC_CFG.spawn.func = _spawn_with_hard_joint_limits_and_gravity_compensation

