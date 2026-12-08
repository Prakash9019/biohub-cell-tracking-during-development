"""Central configuration — paths, physical scale, and all hyperparameters.

Dataclass-based, GPU-adaptive (auto-tunes batch/patch/cache to available VRAM so
the same code runs on a 4 GB GTX 1650 locally and a 16 GB Tesla T4 on Kaggle).
torch is imported lazily inside `adapt_to_gpu` so this module imports even when
torch is unavailable.

Convention: all spatial tuples are (z, y, x). Physical scale is micrometres/voxel.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
import os

# --------------------------------------------------------------------- paths
ROOT = Path(r"E:\biohub-cell-tracking-during-development")
DATA_TRAIN = ROOT / "train"
DATA_TEST = ROOT / "test"
SAMPLE_SUBMISSION = ROOT / "sample_submission.csv"

PKG = ROOT / "biohub"
CKPT_DIR = PKG / "checkpoints"
LOG_DIR = PKG / "logs"
SUB_DIR = PKG / "submissions"

# large intermediates (caches) -> C: scratch (E: is nearly full)
SCRATCH = Path(
    r"C:\Users\plspr\AppData\Local\Temp\claude"
    r"\E--biohub-cell-tracking-during-development"
    r"\dbe7f622-58c4-481c-ba0f-645522ca9208\scratchpad"
)
CACHE_DIR = SCRATCH / "cache"

for _d in (CKPT_DIR, LOG_DIR, SUB_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------- physical scale
SCALE: tuple[float, float, float] = (1.625, 0.40625, 0.40625)   # (z, y, x) µm/voxel
ANISOTROPY: float = SCALE[0] / SCALE[1]                         # 4.0
MAX_DISTANCE_UM: float = 7.0                                    # metric matching cap
SCORE_DIVISION_WEIGHT: float = 0.1
ADJUSTMENT_ALPHA: float = 0.1
EMBRYOS: tuple[str, ...] = ("44b6", "6bba")


# --------------------------------------------------------------------- configs
@dataclass
class DataConfig:
    patch_size: tuple[int, int, int] = (64, 128, 128)   # (z, y, x)
    heatmap_sigma_um: float = 2.0        # Gaussian target sigma in µm (per-axis in voxels below)
    pos_center_fraction: float = 0.8     # fraction of training patches centered on an annotated cell
    norm_low_pct: float = 1.0
    norm_high_pct: float = 99.9
    patches_per_volume: int = 8          # sampled patches per volume per epoch
    val_fraction: float = 0.15           # holdout fraction (embryo-disjoint split preferred)
    holdout_embryo: str | None = None    # e.g. "44b6" -> validate on it, train on the rest
    max_cached_volumes: int = 4          # LRU volume cache size (RAM); tuned by GPU below

    def sigma_voxels(self) -> tuple[float, float, float]:
        """Per-axis Gaussian sigma in voxels from the physical sigma."""
        return tuple(self.heatmap_sigma_um / s for s in SCALE)


@dataclass
class AugConfig:
    enabled: bool = True
    flip: bool = True
    rotate90: bool = True                # k*90° in-plane (yx)
    intensity_scale: tuple[float, float] = (0.8, 1.2)
    intensity_shift: float = 0.05
    gauss_noise_std: float = 0.02
    crop_jitter_vox: int = 8             # ± voxels jitter of the patch center


@dataclass
class ModelConfig:
    name: str = "basic_unet"             # basic_unet | dynunet | unetr | swin_unetr
    in_channels: int = 1
    out_channels: int = 1                # single heatmap channel
    features: tuple[int, ...] = (32, 32, 64, 128, 256, 32)  # MONAI BasicUNet
    dropout: float = 0.0


@dataclass
class LossConfig:
    name: str = "bce"                    # bce | dice | dicece | focal | mse
    pos_weight: float = 20.0             # BCE positive weight (heatmaps are sparse)
    focal_gamma: float = 2.0
    sigmoid: bool = True                 # targets are soft [0,1]; apply sigmoid to logits


@dataclass
class TrainConfig:
    epochs: int = 100
    lr: float = 2e-4
    weight_decay: float = 1e-5
    batch_size: int = 1                  # adapted by GPU
    grad_accum: int = 8                  # effective batch = batch_size * grad_accum
    amp: bool = True                     # mixed precision (auto FP32 fallback in train.py)
    grad_clip: float = 1.0
    scheduler: str = "cosine"            # cosine | none
    warmup_epochs: int = 3
    val_interval: int = 1
    num_workers: int = 0                 # 0 safest on Windows; adapted below
    pin_memory: bool = False             # host RAM is tight (~7.5GB total) -> avoid pinned alloc
    seed: int = 1337
    save_every: int = 1


@dataclass
class InferConfig:
    sw_batch_size: int = 1               # sliding-window batch; adapted by GPU
    roi_size: tuple[int, int, int] = (64, 128, 128)
    overlap: float = 0.25
    mode: str = "gaussian"               # sliding-window blend
    prob_threshold: float = 0.5          # peak acceptance on the probability map
    nms_min_distance_um: float = 4.0     # local-maxima spacing (physical)
    max_nodes_per_volume: int | None = None  # optional cap toward estimated_number_of_nodes


@dataclass
class TrackConfig:
    backend: str = "trackastra"          # trackastra | cellpose_trackastra
    model_name: str = "ctc"              # trackastra pretrained (2D+3D)
    weights_dir: str | None = None       # offline folder for from_folder (Kaggle)
    mode: str = "greedy"                 # greedy | ilp | greedy_nodiv
    # post-processing levers (src/postprocess.py) applied after linking
    do_gap_closing: bool = True
    max_gap: int = 2
    gate_per_frame_um: float = 7.0
    do_divisions: bool = True
    division_gate_um: float = 7.0


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    aug: AugConfig = field(default_factory=AugConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    infer: InferConfig = field(default_factory=InferConfig)
    track: TrackConfig = field(default_factory=TrackConfig)
    device: str = "cuda"
    gpu_name: str = "unknown"
    gpu_mem_gb: float = 0.0

    # ---- serialization ----
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        return path


def adapt_to_gpu(cfg: Config) -> Config:
    """Detect VRAM and tune batch/patch/cache/workers accordingly (in place)."""
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cfg.device = "cuda"
            cfg.gpu_name = props.name
            cfg.gpu_mem_gb = round(props.total_memory / (1024 ** 3), 2)
        else:
            cfg.device = "cpu"
            cfg.gpu_name = "cpu"
            cfg.gpu_mem_gb = 0.0
    except Exception:
        cfg.device = "cpu"
        cfg.gpu_name = "cpu"
        cfg.gpu_mem_gb = 0.0

    mem = cfg.gpu_mem_gb
    if cfg.device == "cpu":
        # correctness only — tiny footprint
        cfg.data.patch_size = (32, 96, 96)
        cfg.infer.roi_size = (32, 96, 96)
        cfg.train.batch_size = 1
        cfg.train.grad_accum = 4
        cfg.train.amp = False
        cfg.infer.sw_batch_size = 1
        cfg.data.max_cached_volumes = 2
    elif mem < 6:            # e.g. GTX 1650 (4 GB)
        cfg.train.batch_size = 1
        cfg.train.grad_accum = 8
        cfg.infer.sw_batch_size = 1
        cfg.data.max_cached_volumes = 3
        cfg.train.amp = True
    elif mem < 12:           # mid-range
        cfg.train.batch_size = 2
        cfg.train.grad_accum = 4
        cfg.infer.sw_batch_size = 2
        cfg.data.max_cached_volumes = 6
    else:                    # T4 (16 GB) and up
        cfg.train.batch_size = 4
        cfg.train.grad_accum = 2
        cfg.infer.sw_batch_size = 4
        cfg.data.max_cached_volumes = 10

    # Windows: default to 0 workers unless explicitly raised (avoids spawn issues)
    if os.name == "nt" and cfg.train.num_workers is None:
        cfg.train.num_workers = 0
    return cfg


def get_config(**overrides) -> Config:
    """Build the default config, adapt to GPU, then apply any dotted overrides.

    Example: get_config(**{"train.lr": 1e-4, "model.name": "dynunet"})
    """
    cfg = adapt_to_gpu(Config())
    for key, val in overrides.items():
        if "." in key:
            section, attr = key.split(".", 1)
            setattr(getattr(cfg, section), attr, val)
        else:
            setattr(cfg, key, val)
    return cfg


# --------------------------------------------------------------- dataset helpers
def dataset_id(path_or_name) -> str:
    name = os.path.basename(str(path_or_name))
    for ext in (".zarr", ".geff"):
        if name.endswith(ext):
            name = name[: -len(ext)]
    return name


def embryo_of(name: str) -> str:
    return dataset_id(name).split("_", 1)[0]


def list_train_ids() -> list[str]:
    return sorted(dataset_id(p) for p in DATA_TRAIN.glob("*.geff"))


def list_test_ids() -> list[str]:
    return sorted(dataset_id(p) for p in DATA_TEST.glob("*.zarr"))


def zarr_path(name: str, split: str = "train") -> Path:
    base = DATA_TRAIN if split == "train" else DATA_TEST
    return base / (dataset_id(name) + ".zarr")


def geff_path(name: str) -> Path:
    return DATA_TRAIN / (dataset_id(name) + ".geff")


if __name__ == "__main__":
    cfg = get_config()
    print(f"device={cfg.device}  gpu={cfg.gpu_name}  mem={cfg.gpu_mem_gb} GB")
    print(f"patch={cfg.data.patch_size}  batch={cfg.train.batch_size}  "
          f"grad_accum={cfg.train.grad_accum}  amp={cfg.train.amp}  "
          f"sw_batch={cfg.infer.sw_batch_size}  cache={cfg.data.max_cached_volumes}")
    print(f"sigma_voxels={tuple(round(s,3) for s in cfg.data.sigma_voxels())}")
    print(f"train ids: {len(list_train_ids())}  test ids: {len(list_test_ids())}")
    p = cfg.save(LOG_DIR / "config_snapshot.json")
    print(f"saved config -> {p}")
