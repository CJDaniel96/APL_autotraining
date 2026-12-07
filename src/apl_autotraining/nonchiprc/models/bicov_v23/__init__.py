"""BiCov v2.3 journal release.

The image-level score is the frozen Anchor-Confirmed BiCov score.  BiCov v2.3
changes dense localization and the final release applies the fixed
Region-coherent display transform to that dense map.
"""

from apl_autotraining.nonchiprc.models.bicov_v23.runtime import (
    BiCovDeploymentModel,
)
from apl_autotraining.nonchiprc.models.bicov_v23.visualization import (
    region_coherent_map,
)

__version__ = "2.3-region-coherent"
__all__ = ["BiCovDeploymentModel", "region_coherent_map"]
