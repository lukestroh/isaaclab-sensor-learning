#!/usr/bin/env python3
"""
Feasibility test: Newton physics + Newton Warp renderer vs an Isaac RTX reference capture of the same rig and trees.

Replays the reference capture's first poses (the same joint states as evaluate_rig.py's capture loop) and compares,
per pose and sensor:

1. kinematics: EEF and camera poses vs the reference (relative to the robot base; poses are teleported kinematically);
2. pixels: valid-pixel masks, depth, and on pixels both renderers count, the tree part (render id -> prim path ->
   custom id), length bin and theta bin decoded from albedo;
3. pose deltas: the bins a pose observes, binned with the pipeline's own code (valid_pixel_mask + frame_bin_keys) and
   compared with the reference's stored ``deltas/`` (hits and bin overlap);
4. speed: forced camera updates of all sensors (render + read-out), like scripts/physx/camera_render_bench.py.

The reference must hold raw images (an RTX capture written before stage 3 of Phase 1, or one written with --save-raw):

    python scripts/newton/newton_feasibility.py --reference <capture.h5> --num-envs 2 --n-poses 20
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--reference", type=str, required=True, help="RTX capture with raw images (and deltas/).")
parser.add_argument("--num-envs", type=int, default=2)
parser.add_argument("--n-poses", type=int, default=20)
parser.add_argument("--bench-updates", type=int, default=20, help="Timed forced camera updates.")
parser.add_argument("--dump", type=str, default=None, help="Save the paired raw pixels of every pose/sensor (.npz).")
parser.add_argument(
    "--ground-truth",
    action="store_true",
    help="Score both renderers against ray-cast ground truth on the exact tree geometry (uv_ground_truth.py): "
    "depth, tree part, length and theta bins. Use a reference from scripts/physx/record_physx_reference.py (raw-color RTX).",
)
parser.add_argument(
    "--reference-joints",
    action="store_true",
    help="Teleport each env to the joint positions the reference was rendered from (joint_states/joint_state, written "
    "by record_physx_reference.py) instead of the commanded joint states: same camera poses in both renderers.",
)
parser.add_argument(
    "--rig-yaml-path",
    type=str,
    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "rigs", "test_rig0.yaml"),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
simulation_app = AppLauncher(args_cli).app

import time  # noqa: E402
import traceback  # noqa: E402

import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
import isaaclab_sensor_learning.tasks  # noqa: E402, F401
from isaaclab_sensor_learning import DATA_DIR  # noqa: E402
from isaaclab_sensor_learning.nbv.nbv import BinLayout, frame_bin_keys, valid_pixel_mask  # noqa: E402
from isaaclab_sensor_learning.nbv.render_ids import RenderIdTable  # noqa: E402
from isaaclab_sensor_learning.tasks.direct.isaaclab_sensor_learning import PHYSICS_BACKEND_TASKS  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils import trial_setup  # noqa: E402


def _t(x) -> torch.Tensor:
    return x.torch if hasattr(x, "torch") else x


def _squeeze(x: torch.Tensor) -> torch.Tensor:
    return x.squeeze(-1) if x.dim() == 4 else x


def load_reference(path: str, n_envs: int, n_poses: int, sensors: list[str]) -> dict:
    """Reference capture: table 1, its render-id table, EEF poses, raw images and deltas for the first poses."""
    ref = {"sensors": {}, "deltas": {}}
    with h5py.File(path, "r") as f:
        if int(f.attrs["num_envs"]) < n_envs:
            raise SystemExit(f"reference has {int(f.attrs['num_envs'])} envs, --num-envs is {n_envs}")
        ref["prim_map"] = {
            f"env_{e}": {k: int(v) for k, v in f[f"trees/env_{e}"].attrs.items() if str(k).startswith("/World")}
            for e in range(n_envs)
        }
        ref["tree_usd"] = [str(f[f"trees/env_{e}"].attrs["tree_usd_path"]) for e in range(n_envs)]
        ref["labels"] = [dict(f[f"trees/env_{e}/instance_labels"].attrs) for e in range(n_envs)]
        ref["eef"] = f["poses/actual_poses/eef_poses"][:n_envs, :n_poses]
        ref["base"] = f["scene_frames/robot_base_pose_w"][:n_envs]  # env grids differ with num_envs: compare in base frame
        for name in sensors:
            g = f[f"sensors/{name}"]
            ref["sensors"][name] = {k: g[k][:n_envs, :n_poses] for k in ("albedo", "depth", "normals", "instance_segmentation", "pose_w", "intrinsic_matrix")}
            ref["sensors"][name]["attrs"] = dict(g.attrs)
        if "joint_states/joint_state" in f:
            ref["joints"] = f["joint_states/joint_state"][:n_envs, :n_poses]
        summary_path = path if "deltas" in f else str(f.attrs["summary_path"])  # a raw dump links its summary
    with h5py.File(summary_path, "r") as f:
        ref["max_incidence_deg"] = float(f["deltas"].attrs["max_incidence_deg"])
        for e in range(n_envs):
            g = f[f"deltas/env_{e}"]
            ref["deltas"][e] = ({k: g[k][()].astype(np.int64) for k in ("instance_idx", "length_bin", "theta_bin", "sensor_idx", "count")},
                                g["pose_offsets"][()])  # fmt: skip
    return ref


def main():
    task = PHYSICS_BACKEND_TASKS["newton"]
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(task, cfg=env_cfg, rig_yaml_path=args_cli.rig_yaml_path)
    env.reset()
    u = env.unwrapped
    robot, sensors, scene, sim, device = u.robot, u.sensors, u.scene, u.sim, u.device
    n_envs, sensor_names = u.num_envs, list(u.sensors)
    eef_id = robot.find_bodies("ur10e__wrist_3_link")[0]

    ref = load_reference(args_cli.reference, n_envs, args_cli.n_poses, sensor_names)
    tree_metadata = trial_setup.get_tree_metadata(env=env)
    newton_trees = [str(tree_metadata[e]["tree_usd_path"]) for e in range(n_envs)]
    same_trees = [os.path.basename(a) == os.path.basename(b) for a, b in zip(newton_trees, ref["tree_usd"])]
    print(f"[NEWTON]: trees match the reference in {sum(same_trees)}/{n_envs} envs")

    layout = BinLayout(n_envs=n_envs, unique_instances=ref["prim_map"], device=device)
    ref_ids = RenderIdTable(ref["prim_map"], device=device)
    for labels in ref["labels"]:
        ref_ids.update(labels)
    new_ids = RenderIdTable(ref["prim_map"], device=device)
    max_inc = ref["max_incidence_deg"]

    with h5py.File(os.path.join(DATA_DIR, "joint_states/joint_states.h5"), "r") as f:
        joint_states = f["joint_states"][: args_cli.n_poses]
    capture_dt = max(float(s.cfg.update_period) for s in sensors.values())
    base_w = robot.data.root_pose_w.torch.clone()
    ref_base = torch.tensor(ref["base"], dtype=torch.float32, device=device)

    def teleport(js: torch.Tensor) -> None:
        """Kinematic teleport: joint state -> forward kinematics, no physics step. (Stepping Featherstone with the
        robot's stiff PD gains at dt = 1/120 diverges; capture only needs the pose, as with PhysX.)"""
        robot.write_joint_state_to_sim_index(position=js, velocity=torch.zeros_like(js))
        sim.physics_manager.forward()
        scene.update(capture_dt)  # cameras outdated by capture_dt -> fresh render at the new pose
        return

    teleport(robot.data.default_joint_pos.clone())

    gt = None
    if args_cli.ground_truth:
        from uv_ground_truth import TreeGroundTruth

        from isaaclab_sensor_learning import TREES_DIR

        gt = TreeGroundTruth(
            sim_utils.get_current_stage(), [f"/World/static/envs/env_{e}/tree" for e in range(n_envs)],
            os.path.join(TREES_DIR, "textures", "mesh_uv.png"), device=device,
        )  # fmt: skip
        gt_custom = np.array([
            ref["prim_map"][f"env_{int(path.split('/envs/env_')[1].split('/')[0])}"].get(
                path.replace("/World/static/envs/", "/World/envs/", 1), -1)
            for path in gt.part_paths
        ])  # fmt: skip
        print(f"[NEWTON]: ground truth mesh: {len(gt.tris)} triangles, {len(gt.part_paths)} parts, "
              f"{int((gt_custom >= 0).sum())} mapped to table 1")  # fmt: skip
        gt_stats = {r: {k: 0 for k in ("truth_px", "both_part", "same_part", "l0", "l1", "t0", "t1")} for r in ("newton", "rtx")}
        gt_depth = {"newton": [], "rtx": []}

    pos_err, rot_err, cam_pos_err, cam_rot_err = [], [], [], []
    dump = {k: [] for k in ("new_albedo", "ref_albedo", "new_part", "ref_part", "new_valid", "ref_valid", "new_depth", "ref_depth")}
    px = {k: 0 for k in ("ref_valid", "new_valid", "both_valid", "both_part", "same_part", "same_l", "same_t", "l_pm1", "t_pm1")}
    depth_diff = []
    delta_stats = {"ref_hits": 0, "new_hits": 0, "shared_bins": 0, "ref_bins": 0, "new_bins": 0}
    if args_cli.reference_joints:
        if "joints" not in ref:
            raise SystemExit("--reference-joints: the reference has no joint_states/joint_state (use record_physx_reference.py)")
        print("[NEWTON]: teleporting to the reference's rendered joint positions (per env)")
    for p, joint_state in enumerate(joint_states):
        if args_cli.reference_joints:
            js = torch.tensor(ref["joints"][:, p], dtype=torch.float32, device=device)
        else:
            js = torch.tensor(joint_state, dtype=torch.float32, device=device).repeat(n_envs, 1)
        teleport(js)
        eef = robot.data.body_pose_w.torch[:, eef_id].reshape(-1, 7)

        ref_eef = torch.tensor(ref["eef"][:, p], device=device)
        # positions relative to the robot base (base orientations are identity in both)
        pos_err.append(((eef[:, :3] - base_w[:, :3]) - (ref_eef[:, :3] - ref_base[:, :3])).norm(dim=-1).cpu())
        rot_err.append(math_utils.quat_error_magnitude(eef[:, 3:7], ref_eef[:, 3:7]).cpu())

        new_keys, ref_keys = [], []
        for s_idx, name in enumerate(sensor_names):
            data = sensors[name].data
            out = data.output
            # the Newton env's trees live at /World/static/envs/env_<i>/tree (shared geometry); the reference's table 1
            # uses /World/envs/env_<i>/tree
            labels = data.info["instance_segmentation"]["idToLabels"]
            new_ids.update({k: str(v).replace("/World/static/envs/", "/World/envs/", 1) for k, v in labels.items()})
            attrs = ref["sensors"][name]["attrs"]
            z_near, z_far = float(attrs["z_near"]), float(attrs["z_far"])
            n_depth, n_inst = _squeeze(_t(out["depth"])), _squeeze(_t(out["instance_segmentation"]))
            n_alb, n_nrm = _t(out["albedo"])[..., :3], _t(out["normals"])[..., :3]
            n_valid = valid_pixel_mask(n_depth, n_nrm, _t(data.quat_w_ros), z_near, z_far, max_inc, "ros")

            r = {k: torch.from_numpy(v[:, p]).to(device) for k, v in ref["sensors"][name].items() if k != "attrs"}
            cam_pos_err.append(((_t(data.pos_w) - base_w[:, :3]) - (r["pose_w"][:, :3] - ref_base[:, :3])).norm(dim=-1).cpu())
            cam_rot_err.append(math_utils.quat_error_magnitude(_t(data.quat_w_ros), r["pose_w"][:, 3:7]).cpu())
            r_valid = valid_pixel_mask(r["depth"], r["normals"], r["pose_w"][:, 3:7], z_near, z_far, max_inc,
                                       str(attrs["pose_w_convention"]))  # fmt: skip

            env_idx = torch.arange(n_envs, device=device)[:, None, None].expand_as(n_valid)
            n_part = torch.where(n_valid, new_ids.lookup(n_inst.to(torch.int64).reshape(-1), env_idx.reshape(-1)).reshape(n_valid.shape), -1)
            r_part = torch.where(r_valid, ref_ids.lookup(r["instance_segmentation"].to(torch.int64).reshape(-1), env_idx.reshape(-1)).reshape(r_valid.shape), -1)
            n_bins, r_bins = layout.uv_color_to_bin(n_alb), layout.uv_color_to_bin(r["albedo"])
            if args_cli.dump:
                for k, v in (("new_albedo", n_alb), ("ref_albedo", r["albedo"]), ("new_part", n_part), ("ref_part", r_part),
                             ("new_valid", n_valid), ("ref_valid", r_valid), ("new_depth", n_depth), ("ref_depth", r["depth"])):  # fmt: skip
                    dump[k].append(v.cpu().numpy())
            both = (n_part >= 0) & (r_part >= 0)
            px["ref_valid"] += int(r_valid.sum())
            px["new_valid"] += int(n_valid.sum())
            px["both_valid"] += int((r_valid & n_valid).sum())
            px["both_part"] += int(both.sum())
            px["same_part"] += int((both & (n_part == r_part)).sum())
            same_part = both & (n_part == r_part)
            dl = (n_bins[..., 0] - r_bins[..., 0]).abs()
            dt = (n_bins[..., 1] - r_bins[..., 1]).abs()
            dt = torch.minimum(dt, layout.n_theta_bins - dt)  # theta is periodic
            px["same_l"] += int((same_part & (dl == 0)).sum())
            px["same_t"] += int((same_part & (dt == 0)).sum())
            px["l_pm1"] += int((same_part & (dl <= 1)).sum())
            px["t_pm1"] += int((same_part & (dt <= 1)).sum())
            dv = r_valid & n_valid
            depth_diff.append((n_depth - r["depth"])[dv].abs().cpu())

            if gt is not None:
                h, w = n_depth.shape[1:]
                cams = {
                    "newton": (_t(data.pos_w), _t(data.quat_w_ros), _t(data.intrinsic_matrices), n_part, n_bins, n_depth),
                    # the RTX camera, moved from its run's env grid into this one (both bases have identity rotation)
                    "rtx": (r["pose_w"][:, :3] - ref_base[:, :3] + base_w[:, :3], r["pose_w"][:, 3:7],
                            r["intrinsic_matrix"], r_part, r_bins, r["depth"]),
                }  # fmt: skip
                for rname, (pos, quat, k_mat, part_img, bins_img, depth_img) in cams.items():
                    truth = gt.cast(pos, quat, k_mat, h, w)
                    t_custom = np.where(truth["part"] >= 0, gt_custom[np.maximum(truth["part"], 0)], -1)
                    t_bins = layout.uv_color_to_bin(torch.from_numpy(truth["color"])).numpy()
                    p_img, b_img, d_img = part_img.cpu().numpy(), bins_img.cpu().numpy(), depth_img.cpu().numpy()
                    st = gt_stats[rname]
                    st["truth_px"] += int((t_custom >= 0).sum())
                    both = (t_custom >= 0) & (p_img >= 0)
                    st["both_part"] += int(both.sum())
                    same = both & (p_img == t_custom)
                    st["same_part"] += int(same.sum())
                    dl = np.abs(b_img[..., 0] - t_bins[..., 0])
                    dtheta = np.abs(b_img[..., 1] - t_bins[..., 1])
                    dtheta = np.minimum(dtheta, layout.n_theta_bins - dtheta)
                    st["l0"] += int((same & (dl == 0)).sum()); st["l1"] += int((same & (dl <= 1)).sum())
                    st["t0"] += int((same & (dtheta == 0)).sum()); st["t1"] += int((same & (dtheta <= 1)).sum())
                    dv = (truth["depth"] > 0) & (d_img > 0) & (d_img < z_far - 1e-3)
                    gt_depth[rname].append(np.abs(d_img - truth["depth"])[dv])

            k = frame_bin_keys(layout, new_ids, n_valid, n_inst, n_alb)
            new_keys.append(k[k >= 0])
        # pose-level bins vs the reference's stored deltas (summed over sensors)
        for e in range(n_envs):
            rows, offsets = ref["deltas"][e]
            sl = slice(offsets[p], offsets[p + 1])
            r_flat = layout.flat_index(
                torch.full((sl.stop - sl.start,), e, device=device),
                *(torch.from_numpy(rows[k][sl]).to(device) for k in ("instance_idx", "length_bin", "theta_bin")),
            )
            r_set = set(r_flat.tolist())
            keys = torch.cat(new_keys)
            env_of = layout.unflatten(keys)[0]
            n_set = set(keys[env_of == e].tolist())
            delta_stats["ref_hits"] += int(rows["count"][sl].sum())
            delta_stats["new_hits"] += int((env_of == e).sum())
            delta_stats["ref_bins"] += len(r_set)
            delta_stats["new_bins"] += len(n_set)
            delta_stats["shared_bins"] += len(r_set & n_set)

    if args_cli.dump:
        np.savez_compressed(args_cli.dump, **{k: np.stack(v) for k, v in dump.items()})
        print(f"[NEWTON]: dumped paired pixels to {args_cli.dump}")
    pos_err, rot_err = torch.cat(pos_err), torch.cat(rot_err)
    print(f"[NEWTON]: kinematics over {args_cli.n_poses} poses x {n_envs} envs: EEF position error median "
          f"{1000 * pos_err.median():.2f} mm, max {1000 * pos_err.max():.2f} mm; rotation error median "
          f"{np.degrees(rot_err.median()):.3f} deg, max {np.degrees(rot_err.max()):.3f} deg")  # fmt: skip
    cam_pos_err, cam_rot_err = torch.cat(cam_pos_err), torch.cat(cam_rot_err)
    print(f"[NEWTON]: camera poses: position error median {1000 * cam_pos_err.median():.2f} mm, max "
          f"{1000 * cam_pos_err.max():.2f} mm; rotation error median {np.degrees(cam_rot_err.median()):.3f} deg, max "
          f"{np.degrees(cam_rot_err.max()):.3f} deg")  # fmt: skip
    print(f"[NEWTON]: valid pixels: RTX {px['ref_valid']}, Newton {px['new_valid']}, both {px['both_valid']}")
    if px["both_part"]:
        print(f"[NEWTON]: on {px['both_part']} pixels both count: same tree part {100 * px['same_part'] / px['both_part']:.1f}%")
    if px["same_part"]:
        n = px["same_part"]
        print(f"[NEWTON]:   same part -> same length bin {100 * px['same_l'] / n:.1f}% (+-1: {100 * px['l_pm1'] / n:.1f}%), "
              f"same theta bin {100 * px['same_t'] / n:.1f}% (+-1: {100 * px['t_pm1'] / n:.1f}%)")  # fmt: skip
    dd = torch.cat(depth_diff)
    if dd.numel():
        print(f"[NEWTON]: depth |Newton - RTX| on both-valid pixels: median {1000 * dd.median():.2f} mm, "
              f"p95 {1000 * dd.quantile(0.95):.2f} mm")  # fmt: skip
    d = delta_stats
    if d["ref_bins"]:
        print(f"[NEWTON]: pose deltas: hits RTX {d['ref_hits']}, Newton {d['new_hits']}; bins RTX {d['ref_bins']}, "
              f"Newton {d['new_bins']}, shared {d['shared_bins']} ({100 * d['shared_bins'] / d['ref_bins']:.1f}% of RTX)")  # fmt: skip

    if gt is not None:
        for rname, st in gt_stats.items():
            dd = np.concatenate(gt_depth[rname]) if gt_depth[rname] else np.zeros(1)
            n_same = max(st["same_part"], 1)
            print(f"[GROUND TRUTH]: {rname:6s}: depth |renderer - truth| median {1000 * np.median(dd):.2f} mm (p95 "
                  f"{1000 * np.percentile(dd, 95):.2f}); same tree part as truth on {100 * st['same_part'] / max(st['both_part'], 1):.1f}% "
                  f"of {st['both_part']} px; on those: length bin exact {100 * st['l0'] / n_same:.1f}% (+-1 {100 * st['l1'] / n_same:.1f}%), "
                  f"theta bin exact {100 * st['t0'] / n_same:.1f}% (+-1 {100 * st['t1'] / n_same:.1f}%)")  # fmt: skip

    # speed: forced updates of every camera (render + read-out)
    period = max(float(s.cfg.update_period) for s in sensors.values())
    times = []
    for i in range(5 + args_cli.bench_updates):
        sim.step()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for s in sensors.values():
            s.update(period, force_recompute=True)
            _ = s.data.output
        torch.cuda.synchronize()
        if i >= 5:
            times.append(time.perf_counter() - t)
    print(f"[NEWTON]: camera update, all {len(sensors)} sensors x {n_envs} envs: {1000 * np.mean(times):.1f} ms "
          f"(+-{1000 * np.std(times):.1f})")  # fmt: skip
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
