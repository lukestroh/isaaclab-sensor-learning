"""NBVMotionMixin (Newton and PhysX envs): joint target filter (velocity-limited, clamped to joint limits, re-anchored
after lag) and the stuck fallback's closest 2 pi-equivalent joint target."""

from types import SimpleNamespace

import torch

from isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning.nbv_motion import NBVMotionMixin


class _Proxy:
    def __init__(self, t):
        self.torch = t
        return


def _env(q0, lower, upper, vmax, dt=0.01):
    """A stand-in with what the filter reads: robot.data (joint pos, limits) and the original target setter."""
    n_envs, n_joints = q0.shape
    data = SimpleNamespace(
        joint_pos=_Proxy(q0.clone()),
        joint_pos_limits=_Proxy(torch.stack([torch.full((n_envs, n_joints), lower), torch.full((n_envs, n_joints), upper)], -1)),
        joint_vel_limits=_Proxy(torch.full((n_envs, n_joints), vmax)),
    )
    sent = []
    robot = SimpleNamespace(data=data, set_joint_position_target_index=lambda **kw: sent.append(kw["target"].clone()))
    env = SimpleNamespace(robot=robot, physics_dt=dt, MAX_TARGET_LAG_STEPS=NBVMotionMixin.MAX_TARGET_LAG_STEPS)
    NBVMotionMixin._filter_position_targets(env)
    return env, sent


def test_targets_move_at_most_the_velocity_limit_per_step():
    env, sent = _env(torch.zeros(2, 3), lower=-10.0, upper=10.0, vmax=2.0, dt=0.01)  # 0.02 per step
    for _ in range(3):
        env.robot.set_joint_position_target_index(target=torch.full((2, 3), 5.0), joint_ids=[0, 1, 2])
    assert [round(float(t[0, 0]), 4) for t in sent] == [0.02, 0.04, 0.06]
    return


def test_targets_are_clamped_to_joint_limits():
    env, sent = _env(torch.full((1, 2), 0.399), lower=-0.4, upper=0.4, vmax=100.0)
    env.robot.set_joint_position_target_index(target=torch.tensor([[0.7, -0.9]]), joint_ids=[0, 1])
    assert torch.allclose(sent[-1], torch.tensor([[0.4, -0.4]]))
    return


def test_target_reanchors_to_a_lagging_joint():
    env, sent = _env(torch.zeros(1, 1), lower=-10.0, upper=10.0, vmax=1.0, dt=0.01)
    for _ in range(30):  # the joint does not move, the target walks ahead 0.01 per step...
        env.robot.set_joint_position_target_index(target=torch.full((1, 1), 5.0), joint_ids=[0])
    lead = float(sent[-1][0, 0])  # ...but never more than MAX_TARGET_LAG_STEPS steps ahead of the joint
    assert lead <= (NBVMotionMixin.MAX_TARGET_LAG_STEPS + 1) * 0.01 + 1e-6
    return


def test_phase_change_restarts_from_the_measured_joint_positions():
    env, sent = _env(torch.zeros(1, 1), lower=-10.0, upper=10.0, vmax=1.0, dt=0.01)
    env.robot.set_joint_position_target_index(target=torch.full((1, 1), 5.0), joint_ids=[0])
    env.robot.data.joint_pos.torch.fill_(3.0)  # teleported (capture) between calls
    env._prev_joint_target = None  # what update_sim_state does
    env.robot.set_joint_position_target_index(target=torch.full((1, 1), 5.0), joint_ids=[0])
    assert round(float(sent[-1][0, 0]), 4) == 3.01
    return


def test_joint_space_fallback_picks_the_closest_2pi_equivalent_within_limits():
    """The fallback target: same EEF pose (wrist joints are 2 pi-periodic), least travel, never outside the limits."""
    import math

    limits = torch.tensor([[[-0.4, 0.4], [-3.142, 3.142], [-6.283, 6.283], [-6.283, 6.283]]])  # slider, elbow, 2 wrists
    hint = torch.tensor([[0.2, 3.0, -5.0, 6.0]])
    q = torch.tensor([[0.0, -3.0, 1.0, -6.0]])
    got = NBVMotionMixin._closest_equivalent(None, hint, q, limits)
    # slider and elbow (range < 2 pi) keep the hint; wrist 1: -5 + 2 pi = 1.28 is closer to q = 1.0;
    # wrist 2: 6 - 2 pi = -0.28 is closer to q = -6.0 than 6.0 is (5.72 vs 12)
    assert torch.allclose(got, torch.tensor([[0.2, 3.0, -5.0 + 2 * math.pi, 6.0 - 2 * math.pi]]), atol=1e-5)
    return
