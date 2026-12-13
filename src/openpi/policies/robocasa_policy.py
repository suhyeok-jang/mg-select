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
class RobocasaInputs(transforms.DataTransformFn):
    """RoboCasa (PandaOmron) inputs, in the GR00T-style key format of the RoboCasa LeRobot datasets and of the
    RoboCasa evaluation env (examples/robocasa)."""

    # Determines which model will be used. Only π0-FAST is supported.
    model_type: _model.ModelType = _model.ModelType.PI0_FAST

    def __call__(self, data: dict) -> dict:
        if self.model_type != _model.ModelType.PI0_FAST:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        # 53-D state -> 16-D: base position (3), base rotation (quat, 4), relative end-effector position (3),
        # relative end-effector rotation (quat, 4), gripper joint positions (2).
        s = np.asarray(data["state"])
        state = np.concatenate([s[:3], s[3:7], s[10:13], s[17:21], s[21:23]])

        # Two third-person views (left, right) and the wrist view.
        names = ("base_0_rgb", "base_1_rgb", "wrist_0_rgb")
        images = (
            _parse_image(data["video.left_view"]),
            _parse_image(data["video.right_view"]),
            _parse_image(data["video.wrist_view"]),
        )
        inputs = {
            "state": state,
            "image": dict(zip(names, images, strict=True)),
            "image_mask": {name: np.True_ for name in names},
        }

        if "annotation.human.action.task_description" in data:
            inputs["prompt"] = data["annotation.human.action.task_description"]

        # 12-D action: base motion (4), control mode (1, binary), end-effector position (3),
        # end-effector rotation (3, axis-angle), gripper close (1, binary). Only available during training.
        if "action" in data:
            inputs["actions"] = np.asarray(data["action"])

        return inputs


@dataclasses.dataclass(frozen=True)
class RobocasaOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        # Keep the other outputs (action tokens, log-probs, confidence scores) and support (N, B, H, D) candidates.
        return {**data, "actions": np.asarray(data["actions"][..., :12])}
