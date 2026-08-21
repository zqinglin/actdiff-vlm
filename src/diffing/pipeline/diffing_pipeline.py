"""
Diffing pipeline for orchestrating model comparison methods.
"""

from importlib import import_module
from typing import Dict, Any
from omegaconf import DictConfig

from .pipeline import Pipeline
from diffing.methods.diffing_method import DiffingMethod


_METHOD_REGISTRY = {
    "kl": ("diffing.methods.kl", "KLDivergenceDiffingMethod"),
    "activation_analysis": (
        "diffing.methods.activation_analysis",
        "ActivationAnalysisDiffingMethod",
    ),
    "crosscoder": ("diffing.methods.crosscoder", "CrosscoderDiffingMethod"),
    "sae_difference": ("diffing.methods.sae_difference", "SAEDifferenceMethod"),
    "pca": ("diffing.methods.pca", "PCAMethod"),
    "activation_difference_lens": (
        "diffing.methods.activation_difference_lens",
        "ActDiffLens",
    ),
    "vlm_activation_difference_lens": (
        "diffing.methods.vlm_activation_difference_lens",
        "VLMActDiffLens",
    ),
    "activation_oracle": (
        "diffing.methods.activation_oracle",
        "ActivationOracleMethod",
    ),
    "diff_mining": ("diffing.methods.diff_mining", "DiffMiningMethod"),
    "weight_amplification": (
        "diffing.methods.amplification.weight_amplification",
        "WeightDifferenceAmplification",
    ),
}


def get_method_class(method_name: str) -> DiffingMethod:
    """Get the appropriate method class for a given method name."""
    if method_name not in _METHOD_REGISTRY:
        raise ValueError(f"Unknown method: {method_name}")
    module_name, class_name = _METHOD_REGISTRY[method_name]
    module = import_module(module_name)
    return getattr(module, class_name)


class DiffingPipeline(Pipeline):
    """
    Pipeline for running diffing methods to analyze differences between models.

    This pipeline can orchestrate multiple diffing methods and chain them together.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg, name="DiffingPipeline")

        # Store diffing configuration
        self.diffing_cfg = cfg.diffing

        # Initialize diffing method
        self.diffing_method = get_method_class(self.diffing_cfg.method.name)(self.cfg)

    def validate_config(self) -> None:
        """Validate the diffing pipeline configuration."""
        super().validate_config()

        # Check diffing-specific configuration
        if not hasattr(self.cfg, "diffing"):
            raise ValueError("Configuration must contain 'diffing' section")

        if not hasattr(self.cfg.diffing, "method"):
            raise ValueError("Diffing configuration must contain 'method' section")

        if not hasattr(self.cfg.diffing.method, "name"):
            raise ValueError("Diffing method configuration must contain 'name'")

        # Check model configuration
        if not hasattr(self.cfg, "model"):
            raise ValueError("Configuration must contain 'model' section")

        if not hasattr(self.cfg, "organism"):
            raise ValueError("Configuration must contain 'organism' section")

        self.logger.info("Diffing pipeline configuration validation passed")

    def run(self) -> Dict[str, Any]:
        """
        Run the diffing pipeline.

        Returns:
            Dictionary containing pipeline metadata and status
        """
        self.logger.info(f"Running diffing method: {self.diffing_cfg.method.name}")

        # Run the diffing method (results are saved to disk internally)
        self.diffing_method.run()

        self.logger.info("Diffing pipeline completed successfully")
