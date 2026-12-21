from isaaclab.utils import configclass

from ..grouped_ray_caster import GroupedRayCasterCameraCfg
from .noisy_camera_cfg import NoisyCameraCfgMixin
from .noisy_grouped_raycaster_camera import NoisyGroupedRayCasterCamera
from isaaclab_nav_task.navigation.utils.noise.self_mesh_depth import SelfMeshDepthNoiseCfg


@configclass
class NoisyGroupedRayCasterCameraCfg(NoisyCameraCfgMixin, GroupedRayCasterCameraCfg):
    """
    Configuration class for the NoisyGroupedRayCasterCamera sensor and manages image transforms and their parameters.
    """

    class_type: type = NoisyGroupedRayCasterCamera

    self_mesh_noise: SelfMeshDepthNoiseCfg | None = None
    """Optional body-depth domain randomization with selectable inpainting.

    None preserves the legacy pipeline. This does not change min_distance.
    """
