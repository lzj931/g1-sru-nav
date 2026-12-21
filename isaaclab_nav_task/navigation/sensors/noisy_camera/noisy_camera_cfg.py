from isaaclab.utils import configclass
from isaaclab.utils.noise import NoiseCfg


@configclass
class NoisyCameraCfgMixin:
    """Configuration mixin for noisy image sensors."""

    noise_pipeline: dict[str, NoiseCfg] = {}
    data_histories: dict[str, int] = {}
