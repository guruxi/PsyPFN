from importlib.metadata import version

from tabpfn.classifier import TabPFNClassifier
from tabpfn.classifier_moe import TabPFNClassifierMoE
from tabpfn.classifier_lora import TabPFNClassifierLora
from tabpfn.misc.debug_versions import display_debug_info
from tabpfn.model.loading import (
    load_fitted_tabpfn_model,
    save_fitted_tabpfn_model,
)
from tabpfn.regressor import TabPFNRegressor

try:
    __version__ = version(__name__)
except ImportError:
    __version__ = "unknown"

__all__ = [
    "TabPFNClassifier",
    "TabPFNRegressor",
    "TabPFNClassifierMoE",
    "TabPFNClassifierLora",
    "base_moe",
    "__version__",
    "display_debug_info",
    "load_fitted_tabpfn_model",
    "save_fitted_tabpfn_model",
]
