"""Pipeline YAML configuration loader for offline batch scripts."""

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/pipeline.yaml")


def load_pipeline_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate top-level pipeline configuration from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Dictionary of pipeline configuration keys and values.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If the parsed YAML content is not a mapping.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Pipeline config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in pipeline config {config_path}, got {type(data)}")
    return data
