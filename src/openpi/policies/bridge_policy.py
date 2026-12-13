import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class BridgeInputs(transforms.DataTransformFn):
    """BridgeData V2 (WidowX) inputs, used for training on Bridge and for SIMPLER-WidowX evaluation."""

    # Determines which model will be used. Only π0-FAST is supported.
    model_type: _model.ModelType = _model.ModelType.PI0_FAST

    def __call__(self, data: dict) -> dict:
        if self.model_type != _model.ModelType.PI0_FAST:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        # One third-person view; the other two image slots are zero images (not masked out for π0-FAST).
        base_image = _parse_image(data["observation/primary_image"])
        names = ("base_0_rgb", "base_1_rgb", "wrist_0_rgb")
        images = (base_image, np.zeros_like(base_image), np.zeros_like(base_image))
        inputs = {
            "state": np.asarray(data["observation/state"]),
            "image": dict(zip(names, images, strict=True)),
            "image_mask": {name: np.True_ for name in names},
        }

        # Actions are only available during training.
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class BridgeOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        # Keep the other outputs (action tokens, log-probs, confidence scores) and support (N, B, H, D) candidates.
        return {**data, "actions": np.asarray(data["actions"][..., :7])}
