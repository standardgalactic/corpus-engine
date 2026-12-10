"""Shared configuration for corpus-analysis utilities."""

import os

from pathlib import Path


ENGINE_ROOT = Path(__file__).resolve().parent

EXPERIMENT_ROOT = (
    ENGINE_ROOT
    / "experiments"
    / "representational-sufficiency"
)


def inventory_directory():

    configured = os.environ.get("CORPUS_INVENTORY")

    if configured:
        directory = Path(configured).expanduser()
    else:
        directory = EXPERIMENT_ROOT / "inventory-v2"

    directory = directory.resolve()

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Inventory directory does not exist: {directory}"
        )

    return directory
