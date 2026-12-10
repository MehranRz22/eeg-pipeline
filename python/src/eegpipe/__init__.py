"""eegpipe: a validated, documented EEG processing workflow (preprocessing, spectral and connectivity features, QC).

Stages: io -> preprocessing -> spectral -> connectivity / spatial -> validation -> provenance.
Defaults reproduce the v3.1 pipeline validated on OpenNeuro ds007526 (resting and walking EEG, Parkinson's disease).
"""
from .config import DEFAULT_CONFIG, config_hash, load_config, save_config

__version__ = "1.0.0"
__all__ = ["DEFAULT_CONFIG", "load_config", "save_config", "config_hash", "__version__"]
