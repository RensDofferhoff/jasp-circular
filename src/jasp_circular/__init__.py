"""NEO JASP Python Circular Statistics module (`jaspCircularNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .descriptives import CircularDescriptivesOptions, circular_descriptives
from .multiple_sample import CircularMultipleSampleOptions, circular_multiple_sample_tests
from .one_sample import CircularOneSampleOptions, circular_one_sample_tests

_UI_DIR = Path(str(files("jasp_circular") / "jaspCircularNeo"))

MODULE = jasp.JaspModule(
    name="jaspCircularNeo",
    version="0.1.0",
    analyses={
        "CircularStatisticsDescriptives": circular_descriptives,
        "CircularStatisticsOneSampleTests": circular_one_sample_tests,
        "CircularStatisticsMultipleSampleTests": circular_multiple_sample_tests,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "CircularDescriptivesOptions",
    "CircularMultipleSampleOptions",
    "CircularOneSampleOptions",
    "circular_descriptives",
    "circular_multiple_sample_tests",
    "circular_one_sample_tests",
]
