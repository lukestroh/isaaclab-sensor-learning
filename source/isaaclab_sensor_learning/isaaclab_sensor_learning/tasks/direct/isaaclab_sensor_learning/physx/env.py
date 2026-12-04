"""
``SensorLearningEnv`` on PhysX / Isaac RTX, with the UV texture read as raw data and the shared NBV motion model
(``nbv_motion.py``). Task ``Template-Sensor-Learning-PhysX-Direct-v0`` (``physx/__init__.py``).

UV texture: the trees' ``UsdUVTexture`` has no ``inputs:sourceColorSpace``; for an 8-bit PNG the default ("auto")
means sRGB, so RTX linearizes the UV ramp and the albedo output (from which bins are decoded) is not the stored
value. ``_setup_scene`` sets ``inputs:sourceColorSpace = "raw"`` on every ``UsdUVTexture`` after the scene is spawned
and before anything is rendered (the tree files are unchanged). Even so, RTX bins remain inaccurate against ray-cast
ground truth (2026-11-04: length 44.9% / theta 9.3% exact, Newton 98.5% / 95.9%); Newton is the default backend.
"""
import isaaclab.sim as sim_utils
from pxr import Sdf, Usd, UsdShade

from ..nbv_motion import NBVMotionMixin
from ..sensor_learning_env import SensorLearningEnv
from ..sensor_learning_env_cfg import SensorLearningEnvCfg


def set_uv_textures_raw(stage: Usd.Stage) -> int:
    """Set ``inputs:sourceColorSpace = "raw"`` on every UsdUVTexture shader; returns how many were set."""
    n = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        if shader.GetIdAttr().Get() != "UsdUVTexture":
            continue
        shader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        n += 1
    return n


class SensorLearningPhysxEnv(NBVMotionMixin, SensorLearningEnv):
    cfg: SensorLearningEnvCfg

    def __init__(self, cfg: SensorLearningEnvCfg, rig_yaml_path: str, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, rig_yaml_path, render_mode, **kwargs)
        self._init_nbv_motion()
        return

    def _setup_scene(self):
        super()._setup_scene()
        n = set_uv_textures_raw(sim_utils.get_current_stage())
        if n == 0:
            raise RuntimeError("no UsdUVTexture shaders found: the UV texture color space could not be set")
        print(f"[INFO]: UV textures read as raw data: {n} UsdUVTexture shaders")
        return
