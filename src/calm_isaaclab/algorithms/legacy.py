"""Load the original CALM learning code without importing the Isaac Gym runtime."""

from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType

import torch


@contextmanager
def training_imports():
    """Supply the only Isaac Gym tensor helper used by the original agents."""
    module_name = "isaacgym.torch_utils"
    if module_name in sys.modules:
        yield
        return

    def to_torch(value, dtype=torch.float32, device="cuda:0", requires_grad=False):
        return torch.tensor(value, dtype=dtype, device=device, requires_grad=requires_grad)

    tensor_utils = ModuleType(module_name)
    tensor_utils.to_torch = to_torch
    sys.modules[module_name] = tensor_utils
    try:
        yield
    finally:
        del sys.modules[module_name]


def learning_module(name):
    # The source distribution uses absolute imports rooted at the original calm/ directory.
    calm = str(Path(__file__).resolve().parents[3] / "calm")
    sys.path.insert(0, calm)
    try:
        return import_module(f"learning.{name}")
    finally:
        sys.path.remove(calm)
