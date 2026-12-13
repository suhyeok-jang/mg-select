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
class DroidRealWorldInputs(transforms.DataTransformFn):
    """Inputs of a DROID-setup Franka (joint position control) for fine-tuning π0-FAST-DROID on your own
    teleoperated demonstrations (see examples/droid/convert_teleop_to_lerobot.py)."""

    # Determines which model will be used. Only π0-FAST is supported.
    model_type: _model.ModelType = _model.ModelType.PI0_FAST

    def __call__(self, data: dict) -> dict:
        if self.model_type != _model.ModelType.PI0_FAST:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        # 8-D state: 7 joint positions + gripper position.
        base_image = _parse_image(data["observation/exterior_image_left"])
        wrist_image = _parse_image(data["observation/wrist_image_left"])
        names = ("base_0_rgb", "base_1_rgb", "wrist_0_rgb")
        images = (base_image, np.zeros_like(base_image), wrist_image)
        inputs = {
            "state": np.asarray(data["state"]),
            "image": dict(zip(names, images, strict=True)),
            "image_mask": {name: np.True_ for name in names},
        }

        # 8-D action (joint position targets + gripper position), only available during training.
        if "action" in data:
            inputs["actions"] = np.asarray(data["action"])

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class DroidRealWorldOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        # Keep the other outputs (action tokens, log-probs, confidence scores) and support (N, B, H, D) candidates.
        return {**data, "actions": np.asarray(data["actions"][..., :8])}
