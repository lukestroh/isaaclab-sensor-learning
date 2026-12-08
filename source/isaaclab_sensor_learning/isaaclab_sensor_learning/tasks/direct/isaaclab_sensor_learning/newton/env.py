"""
``SensorLearningEnv`` on Newton: Newton physics (MuJoCo-Warp) and the Newton Warp renderer (Warp ray tracing over the
Newton model, per-pixel shape index for segmentation) for the rig's cameras, with the shared NBV motion model
(``nbv_motion.py``). Task ``Template-Sensor-Learning-Newton-Direct-v0`` (``newton/__init__.py``).
"""
import glob
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.cloner import grid_transforms
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from isaaclab_sensor_learning import TREES_DIR
from isaaclab_sensor_learning.sensor.generate_rig import RigGenerator

from ..nbv_motion import NBVMotionMixin
from ..sensor_learning_env import SensorLearningEnv
from . import import_patch
from .env_cfg import SensorLearningNewtonEnvCfg

TREE_OFFSET = (0.0, 2.0, 0.0)  # tree position in its env, as SensorLearningSceneCfg.trees.init_state.pos


def newton_renderer_cfg() -> NewtonWarpRendererCfg:
    """Renderer for the rig's cameras: raw outputs, matching what the RTX path stores (see generate_rig.py)."""
    return NewtonWarpRendererCfg(
        enable_textures=True,  # albedo must sample the UV texture: the bins are decoded from its colors
        colorize_instance_segmentation=False,  # int32 ids + idToLabels, like the RTX path
        colorize_semantic_segmentation=False,
        depth_clipping_behavior="max",  # as the RTX cameras (generate_rig.py)
    )


def add_static_trees(scene_cfg) -> None:
    """
    Declare each env's tree as a scene asset outside the env namespace, at ``/World/static/envs/env_<i>/tree``: env i
    gets the i-th ``*_uv.usda`` (as the PhysX scene's ``MultiUsdFileCfg``), at its env origin + ``TREE_OFFSET``.

    Prims outside ``/World/envs/env_<i>`` become the scene's global paths, which Newton imports once as shared static
    geometry, outside the per-env worlds; the worlds then hold only the identical robot. The ``envs/env_<i>`` in the
    path keeps every part assigned to its env (``trial_setup.get_tree_metadata``, the render-id lookup). No rigid-body
    or collision properties: the trees never move. Cameras see only their own env's tree (envs are 5 m apart, the
    sensors' far clip is 3.4 m).
    """
    usd_paths = sorted(glob.glob(os.path.join(TREES_DIR, "models", "*_uv.usda")))
    origins, _ = grid_transforms(scene_cfg.num_envs, scene_cfg.env_spacing)  # where the scene places the env Xforms
    for env_idx, origin in enumerate(origins.tolist()):
        setattr(
            scene_cfg,
            f"tree_env_{env_idx}",
            AssetBaseCfg(
                prim_path=f"/World/static/envs/env_{env_idx}/tree",
                spawn=sim_utils.UsdFileCfg(usd_path=usd_paths[env_idx % len(usd_paths)]),
                init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(o + d for o, d in zip(origin, TREE_OFFSET))),
            ),
        )
    return


class SensorLearningNewtonEnv(NBVMotionMixin, SensorLearningEnv):
    cfg: SensorLearningNewtonEnvCfg

    def __init__(self, cfg: SensorLearningNewtonEnvCfg, rig_yaml_path: str, render_mode: str | None = None, **kwargs):
        add_static_trees(cfg.scene)  # before the scene is built: global paths are collected then
        import_patch.apply()  # skip the importer's redundant work for the static trees (see that module)
        super().__init__(cfg, rig_yaml_path, render_mode, **kwargs)
        print(f"[INFO]: Newton import patch: {import_patch.release_caches()}")
        self._init_nbv_motion()
        return

    def _setup_scene(self):
        """``SensorLearningEnv._setup_scene`` (without its debug plot), with the cameras on the Newton renderer."""
        self.eef_layout_dict = {
            **self._rig_cfg["layout"],
            **self._rig_template["constraints"],
        }
        self.rig_generator = RigGenerator(rig_sensor_cfgs=self._rig_cfg["sensors"])
        self.eef_sensor_layout = self.rig_generator.generate_eef_layout(layout_dict=self.eef_layout_dict)
        self.eef_sensor_cfgs = self.rig_generator.generate_eef_sensor_cfgs(sensor_layout=self.eef_sensor_layout)
        for sensor_dict in self.eef_sensor_cfgs.values():
            sensor_dict["cfg"].renderer_cfg = newton_renderer_cfg()

        self.robot = self.scene.articulations["robot"]
        self.eef_sensors = self.rig_generator.generate_rig(sensor_cfgs=self.eef_sensor_cfgs)
        self.scene.sensors.update(self.eef_sensors)
        self.sensors = self.scene.sensors

        frame_marker_cfg = FRAME_MARKER_CFG.copy()
        frame_marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        self.eef_markers = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_current"))
        self.goal_markers = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_goal"))

        self.scene.filter_collisions()
        return
