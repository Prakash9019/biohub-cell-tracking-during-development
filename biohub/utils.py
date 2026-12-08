"""Generic utilities: seeding, normalization, peak detection, meters, timing."""
from __future__ import annotations
import os
import random
import time
import contextlib
import numpy as np

from . import config as C


# --------------------------------------------------------------------- seeding
def set_seed(seed: int = 1337, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.benchmark = True
    except Exception:
        pass


def seed_worker(worker_id: int) -> None:
    """DataLoader worker seeding for reproducibility."""
    import torch
    wseed = torch.initial_seed() % 2 ** 32
    np.random.seed(wseed)
    random.seed(wseed)


# --------------------------------------------------------------------- device
def get_device(prefer_cuda: bool = True):
    import torch
    return torch.device("cuda" if (prefer_cuda and torch.cuda.is_available()) else "cpu")


@contextlib.contextmanager
def autocast_ctx(enabled: bool, device_type: str = "cuda"):
    """AMP autocast that no-ops cleanly on CPU / when disabled."""
    import torch
    if enabled and device_type == "cuda" and torch.cuda.is_available():
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            yield
    else:
        yield


# --------------------------------------------------------------- normalization
def normalize(vol: np.ndarray, low: float, high: float) -> np.ndarray:
    """Clip to [low, high] and scale to [0,1] float32."""
    vol = vol.astype(np.float32)
    if high <= low:
        high = low + 1.0
    return np.clip((vol - low) / (high - low), 0.0, 1.0)


def percentile_bounds(vol: np.ndarray, low_pct: float, high_pct: float) -> tuple[float, float]:
    """Percentile intensity bounds; robust to the heavy-tailed fluorescence."""
    flat = np.asarray(vol).ravel()
    lo = float(np.percentile(flat, low_pct))
    hi = float(np.percentile(flat, high_pct))
    return lo, hi


# --------------------------------------------------------------- peak detection
def detect_peaks(prob: np.ndarray, threshold: float = 0.5,
                 min_distance_um: float = 4.0, scale=C.SCALE,
                 max_peaks: int | None = None) -> np.ndarray:
    """Local maxima of a 3D probability map -> (N,3) integer (z,y,x) coords.

    Anisotropy-aware: the exclusion footprint is set per-axis from the physical
    `min_distance_um` divided by the voxel size, so z (coarser) uses fewer voxels.
    """
    from skimage.feature import peak_local_max
    prob = np.asarray(prob, dtype=np.float32)
    min_dist_vox = [max(1, int(round(min_distance_um / s))) for s in scale]
    # peak_local_max uses a single min_distance; approximate anisotropy via a
    # per-axis footprint (box) so nearby z-slices aren't over-suppressed.
    footprint = np.ones([2 * d + 1 for d in min_dist_vox], dtype=bool)
    coords = peak_local_max(
        prob, threshold_abs=float(threshold), footprint=footprint,
        exclude_border=False,
    )
    if max_peaks is not None and len(coords) > max_peaks:
        # keep the strongest peaks
        vals = prob[tuple(coords.T)]
        keep = np.argsort(vals)[::-1][:max_peaks]
        coords = coords[keep]
    return coords.astype(int)


# --------------------------------------------------------------------- meters
class AverageMeter:
    """Running average of a scalar."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.sum += float(val) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


@contextlib.contextmanager
def timer(name: str = "", verbose: bool = True):
    t0 = time.time()
    yield
    if verbose:
        print(f"[{name}] {time.time() - t0:.2f}s")


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    set_seed(0)
    # synthetic prob map with 3 clear peaks
    prob = np.zeros((32, 96, 96), np.float32)
    for (z, y, x) in [(10, 20, 20), (10, 60, 60), (25, 40, 80)]:
        prob[z, y, x] = 1.0
    from scipy.ndimage import gaussian_filter
    prob = gaussian_filter(prob, sigma=(1.2, 4.9, 4.9))
    prob /= prob.max()
    peaks = detect_peaks(prob, threshold=0.3, min_distance_um=4.0)
    print("detected peaks (z,y,x):\n", peaks)
    m = AverageMeter(); [m.update(v) for v in (1, 2, 3)]
    print("AverageMeter avg(1,2,3) =", m.avg)
    print("normalize range:", normalize(np.array([0, 50, 100, 5000]), 10, 1000).round(3))
