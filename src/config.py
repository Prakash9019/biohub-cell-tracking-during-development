"""Central config: paths, physical scale, metric constants, model defaults.

Notes on environment (local dev machine):
- The bundled GPU runtime exposes the GTX 1650 (4GB) through CUDA. Model code
  still detects CUDA dynamically so validation remains portable to Kaggle.
- E: drive is nearly full (~3.7GB). Write all large intermediates to SCRATCH (C:).
"""
from __future__ import annotations
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
# Override via BIOHUB_ROOT env var on Kaggle (e.g. /kaggle/input/<comp-slug>).
ROOT = Path(os.environ.get("BIOHUB_ROOT", r"E:\biohub-cell-tracking-during-development"))
TRAIN_DIR = ROOT / "train"
TEST_DIR = ROOT / "test"
SAMPLE_SUBMISSION = ROOT / "sample_submission.csv"

# Large intermediates go here (C: scratchpad locally; /kaggle/working on Kaggle).
SCRATCH = Path(os.environ.get(
    "BIOHUB_SCRATCH",
    r"C:\Users\plspr\AppData\Local\Temp\claude"
    r"\E--biohub-cell-tracking-during-development"
    r"\dbe7f622-58c4-481c-ba0f-645522ca9208\scratchpad",
))
SCRATCH.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- physical scale
# micrometres per voxel, order (z, y, x). From host io.py DEFAULT_SCALE.
SCALE = (1.625, 0.40625, 0.40625)
# Cellpose z-rescale factor = z_spacing / xy_spacing
ANISOTROPY = SCALE[0] / SCALE[1]  # = 4.0

# ---------------------------------------------------------------- metric constants
# score = adj_edge_jaccard + SCORE_DIVISION_WEIGHT * division_jaccard
MAX_DISTANCE_UM = 7.0          # bipartite matching cap (scaled distance)
SCORE_DIVISION_WEIGHT = 0.1
ADJUSTMENT_ALPHA = 0.1         # over-prediction penalty alpha

# ---------------------------------------------------------------- dataset helpers
EMBRYOS = ("44b6", "6bba")     # the two train embryos (test = new embryos)


def dataset_id(path_or_name) -> str:
    """'44b6_0113de3b.zarr' -> '44b6_0113de3b'."""
    name = os.path.basename(str(path_or_name))
    for ext in (".zarr", ".geff"):
        if name.endswith(ext):
            name = name[: -len(ext)]
    return name


def embryo_of(name: str) -> str:
    """'44b6_0113de3b' -> '44b6' (first underscore-delimited segment)."""
    return dataset_id(name).split("_", 1)[0]


def list_train_ids() -> list[str]:
    return sorted(dataset_id(p) for p in TRAIN_DIR.glob("*.geff"))


def list_test_ids() -> list[str]:
    return sorted(dataset_id(p) for p in TEST_DIR.glob("*.zarr"))


def zarr_path(name: str, split: str = "train") -> Path:
    base = TRAIN_DIR if split == "train" else TEST_DIR
    return base / (dataset_id(name) + ".zarr")


def geff_path(name: str) -> Path:
    return TRAIN_DIR / (dataset_id(name) + ".geff")


# ---------------------------------------------------------------- detection defaults
# Installed cellpose is v4 (4.2.1) -> single generalist model 'cpsam' (Cellpose-SAM).
CELLPOSE = dict(
    pretrained_model="cpsam",  # v4 generalist; v3 had 'nuclei'/'cyto3'
    do_3D=False,               # 2.5D: per-z 2D segmentation + stitch across z
    stitch_threshold=0.4,
    anisotropy=ANISOTROPY,     # only used when do_3D=True
    diameter=None,             # None -> model default; tune per cohort
    cellprob_threshold=0.0,
    flow_threshold=0.4,
    min_size=15,
    batch_size=8,
)

# percentile-clip normalization (falls back to these if image_statistics absent)
NORM_PCT = (1.0, 99.9)
