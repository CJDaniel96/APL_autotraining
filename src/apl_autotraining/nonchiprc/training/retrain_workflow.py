"""Compatibility entry point: both fastv9 commands use the same workflow."""

import sys

import apl_autotraining.nonchiprc.training.retrain_workflow_v2 as implementation

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
