"""HiSup: hierarchical supervision for polygonal building mapping (pure PyTorch/NumPy port).

Importing this package registers the ``hisup`` model (``MODELS``) and target encoder
(``ENCODERS``).
"""

from .afm import afm_bruteforce, afm_offsets, compute_afm
from .encoder import HiSupEncoder, polygon_junctions
from .heads import ECA, HiSupHead
from .losses import DEFAULT_LOSS_WEIGHTS, hisup_losses, sigmoid_l1_loss
from .model import PRETRAINED_URLS, HiSupVectorizer
from .polygonize import get_pred_junctions, hisup_polygonize

__all__ = [
    "afm_bruteforce",
    "afm_offsets",
    "compute_afm",
    "HiSupEncoder",
    "polygon_junctions",
    "ECA",
    "HiSupHead",
    "DEFAULT_LOSS_WEIGHTS",
    "hisup_losses",
    "sigmoid_l1_loss",
    "HiSupVectorizer",
    "PRETRAINED_URLS",
    "get_pred_junctions",
    "hisup_polygonize",
]
