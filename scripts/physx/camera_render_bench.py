#!/usr/bin/env python3
"""
Benchmark the cost of forced Isaac RTX camera updates (render + annotators), per sensor, at a fixed robot pose.

Each camera update is split into phases (Isaac Lab's RTX renderer, ``isaac_rtx_renderer.py``):
  - render_pump: ``ensure_isaac_rtx_render_update`` -> ``app.update()``. Runs the RTX render AND Replicator's
    annotator graph (including segmentation post-processing) for every render product. Only the first camera
    update after a physics step pumps; the rest are no-ops.
  - get_data/<type>: each annotator's ``get_data()`` (fetches the buffer and, for segmentation, ``idToLabels``).
  - copy: the rest (Isaac Lab's warp untiling / clipping kernels into the sensor buffers).

The camera data types come from the SL_CAMERA_DATA_TYPES environment variable (see sensor/generate_rig.py), so each
variant is a separate launch:

    SL_CAMERA_DATA_TYPES=albedo,depth,normals,instance_segmentation \
        python scripts/physx/camera_render_bench.py --num-envs 20
    SL_CAMERA_DATA_TYPES=albedo,depth,normals python scripts/physx/camera_render_bench.py --num-envs 20
"""
import argparse
import os
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num-envs", type=int, default=20)
parser.add_argument("--task", type=str, default=None, help="Default: the PhysX backend task.")
parser.add_argument(
    "--rig-yaml-path",
    type=str,
    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "rigs", "test_rig0.yaml"),
)
parser.add_argument("--n-updates", type=int, default=40, help="Timed forced updates (after a few warm-up updates).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
simulation_app = AppLauncher(args_cli).app

import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_physx.renderers.isaac_rtx_renderer as rtx_renderer  # noqa: E402

import isaaclab_sensor_learning.tasks  # noqa: E402, F401
from isaaclab_sensor_learning.sensor.generate_rig import CAMERA_DATA_TYPES  # noqa: E402
from isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning import PHYSICS_BACKEND_TASKS  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main():
    task = args_cli.task or PHYSICS_BACKEND_TASKS["physx"]
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(task, cfg=env_cfg, rig_yaml_path=args_cli.rig_yaml_path)
    env.reset()
    sim, sensors = env.unwrapped.sim, env.unwrapped.sensors
    period = max(float(s.cfg.update_period) for s in sensors.values())

    def sync():
        torch.cuda.synchronize()
        return

    # phase name -> seconds accumulated in the current update (reset per update)
    phases: dict[str, float] = {}

    def timed(name, fn):
        def wrapper(*args, **kwargs):
            sync()
            t = time.perf_counter()
            out = fn(*args, **kwargs)
            sync()
            phases[name] = phases.get(name, 0.0) + time.perf_counter() - t
            return out

        return wrapper

    # render() looks the pump up in its own module namespace, so patch it there
    rtx_renderer.ensure_isaac_rtx_render_update = timed("render_pump", rtx_renderer.ensure_isaac_rtx_render_update)
    for sensor in sensors.values():
        render_data = getattr(sensor, "_render_data", None)
        for data_type, annotator in (getattr(render_data, "annotators", None) or {}).items():
            annotator.get_data = timed(f"get_data/{data_type}", annotator.get_data)

    per_sensor = {name: [] for name in sensors}
    totals, sim_steps = [], []
    phase_totals: dict[str, list[float]] = {}
    for i in range(5 + args_cli.n_updates):
        sync()
        t = time.perf_counter()
        sim.step()
        sync()
        step_s = time.perf_counter() - t
        phases.clear()
        start = time.perf_counter()
        for name, sensor in sensors.items():
            t = time.perf_counter()
            sensor.update(period, force_recompute=True)  # dt = update period -> outdated -> render + annotators
            _ = sensor.data.output  # make sure buffers are filled
            sync()
            if i >= 5:
                per_sensor[name].append(time.perf_counter() - t)
        if i >= 5:
            total = time.perf_counter() - start
            totals.append(total)
            sim_steps.append(step_s)
            phases["copy"] = total - sum(phases.values())
            for k, v in phases.items():
                phase_totals.setdefault(k, []).append(v)

    n_tiles = len(sensors) * env.unwrapped.num_envs
    print(f"[BENCH]: data_types={CAMERA_DATA_TYPES} envs={env.unwrapped.num_envs} sensors={len(sensors)}")
    print(f"[BENCH]: all sensors per update: {1000 * np.mean(totals):.1f} ms "
          f"(+-{1000 * np.std(totals):.1f}), {1000 * np.mean(totals) / n_tiles:.2f} ms per env-sensor tile")  # fmt: skip
    for name, ts in per_sensor.items():
        print(f"[BENCH]:   {name}: {1000 * np.mean(ts):.1f} ms")
    print(f"[BENCH]: phases per update (all sensors), sim.step() before the update: {1000 * np.mean(sim_steps):.1f} ms")
    for k, v in sorted(phase_totals.items(), key=lambda kv: -np.mean(kv[1])):
        print(f"[BENCH]:   {k:<40}{1000 * np.mean(v):8.1f} ms  {100 * np.mean(v) / np.mean(totals):5.1f}%")
    env.close()
    return


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except Exception:
        # simulation_app.close() ends the process before Python would print the traceback, so print it here and
        # pass a nonzero exit code through close()
        traceback.print_exc()
        exit_code = 1
    finally:
        simulation_app.close(exit_code=exit_code)
    sys.exit(exit_code)
