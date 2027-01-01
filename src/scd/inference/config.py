from dataclasses import dataclass, replace
from typing import Any
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[3]

@dataclass(frozen=True)
class DeployConfig:
    dem_path: str
    resolutions: tuple
    device: str = "cpu"
    nodata: float = -9999
    native_res: float = 30

    # tiling
    tile_size: int = 800
    stride_frac: float = 0.75
    sigma_px: int = 15
    batch_size: int = 16

    # Mask-RCNN detection
    score_threshold: float = 0.60 # tuned
    mask_threshold: float = 0.00

    # merging across resolutions
    merge_band: int = 1600
    object_threshold: float = 0.50 # threshold for splitting max_prob map into objects for resolution-weighted max voting algorithm.
    size_sigma: float = 0.6
    object_fraction: float = 0.15 # midpoint of 0.1 and 0.2, which are used as object fractions in making the dataset. 
    keep_threshold : float = 0.5 # final threshold for keeping objects after resolution-weighted max voting algorithm.
 
    # veto
    to_veto: bool = True
    veto_threshold: float = 0.60
    veto_batch_size: int = 16
    veto_context_tile_size: int = 800
    veto_object_fraction: float = 0.35

    context_scale: float = 8.0 
    min_context_width_m: float = 800.0
    max_context_width_m: float = 40000.0 # can have depressions of interest up to 5km in size, as seen in parts of Kazakhstan. Therefore 5km * 8.0 context size (which is fairly arbitrary, gives 40km realistic max.)

    # shapefile export
    export_threshold: float = 0.40
    min_object_m2: float = 400.0  # 20m x 20m
    min_native_pixels: int = 25
    requested_returns: set = None

    # memory management
    temp_root: Path = REPO_ROOT / "temp"

_cfg = None

def init(**kwargs: Any) -> DeployConfig:
    """Create and store the deployment configuration.

    Returns:
        The active deployment configuration.
    """
    global _cfg
    _cfg = DeployConfig(**kwargs)
    return _cfg


def update(**kwargs: Any) -> DeployConfig:
    """Update the active deployment configuration.

    Returns:
        The updated deployment configuration.
    """
    global _cfg
    _cfg = replace(get(), **kwargs)
    return _cfg


def use(cfg: DeployConfig) -> DeployConfig:
    """Set the active deployment configuration.

    Args:
        cfg: Configuration to make active.

    Returns:
        The active configuration.
    """
    global _cfg
    _cfg = cfg
    return cfg


def get() -> DeployConfig:
    """Return the active deployment configuration.

    Returns:
        The active deployment configuration.
    """
    if _cfg is None:
        raise RuntimeError("config.init() has not been called")
    return _cfg