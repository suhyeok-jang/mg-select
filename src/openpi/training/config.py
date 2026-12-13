"""See _CONFIGS for the list of available configs."""

import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import pathlib
from typing import Any, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

import openpi.models.model as _model
import openpi.models.pi0 as pi0
import openpi.models.pi0_fast as pi0_fast
import openpi.models.tokenizer as _tokenizer
import openpi.policies.bridge_policy as bridge_policy
import openpi.policies.droid_policy as droid_policy
import openpi.policies.droid_realworld_policy as droid_realworld_policy
import openpi.policies.libero_policy as libero_policy
import openpi.policies.robocasa_policy as robocasa_policy
import openpi.shared.download as _download
import openpi.shared.normalize as _normalize
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter

# Base checkpoints released by Physical Intelligence.
PI0_FAST_BASE = "gs://openpi-assets/checkpoints/pi0_fast_base/params"
PI0_FAST_DROID = "gs://openpi-assets/checkpoints/pi0_fast_droid/params"


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats and the action vocabulary) that will be used to set up
    the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.
    """

    # Assets directory. If not provided, the config assets_dirs will be used.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                assert isinstance(model_config, pi0_fast.Pi0FASTConfig)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        # Condition dropout for joint training (MG-Select*). Inference switches this transform to
                        # inference mode, see `policy_config.create_trained_policy`.
                        _transforms.TokenizeFASTInputs(
                            _tokenizer.FASTTokenizer(model_config.max_token_len),
                            drop_text_p=model_config.text_dropout_p,
                            drop_state_p=model_config.state_dropout_p,
                            drop_text_state_p=model_config.text_state_dropout_p,
                            train=True,
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            _tokenizer.FASTTokenizer(model_config.max_token_len),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def assets_dir(self, assets_dirs: pathlib.Path) -> epath.Path:
        return epath.Path(self.assets.assets_dir or assets_dirs)

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(self.assets_dir(assets_dirs), asset_id),
            # π0-FAST uses quantile normalization.
            use_quantile_norm=model_config.model_type == ModelType.PI0_FAST,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """LIBERO (physical-intelligence/libero). Actions in the dataset are already delta end-effector actions."""

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(action_dim=model_config.action_dim, model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=ModelTransformFactory()(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotRobocasaDataConfig(DataConfigFactory):
    """RoboCasa kitchen, 24 atomic tasks, N demonstrations per task (examples/robocasa/make_robocasa_subset.py)."""

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "video.left_view": "observation.images.left_view",
                        "video.right_view": "observation.images.right_view",
                        "video.wrist_view": "observation.images.wrist_view",
                        "state": "observation.state",
                        "annotation.human.action.task_description": "prompt",
                        "action": "action",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[robocasa_policy.RobocasaInputs(model_type=model_config.model_type)],
            outputs=[robocasa_policy.RobocasaOutputs()],
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=ModelTransformFactory()(model_config),
            action_sequence_keys=("action",),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotBridgeDataConfig(DataConfigFactory):
    """BridgeData V2 in LeRobot format (IPEC-COMMUNITY/bridge_orig_lerobot), evaluated on SIMPLER-WidowX."""

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/primary_image": "observation.images.image_0",
                        "observation/state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[bridge_policy.BridgeInputs(model_type=model_config.model_type)],
            outputs=[bridge_policy.BridgeOutputs()],
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=ModelTransformFactory()(model_config),
            action_sequence_keys=("action",),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDroidRealWorldDataConfig(DataConfigFactory):
    """Teleoperated demonstrations on a DROID-setup Franka: an exterior and a wrist camera, 8-D state and action
    (7 joint positions + gripper position), with the task instruction as the LeRobot task. The dataset is not released.

    The image keys carry the serial numbers of our cameras; change them to match your dataset.
    """

    exterior_image_key: str = "observation.images.34022131_left"
    wrist_image_key: str = "observation.images.10623639_left"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_left": self.exterior_image_key,
                        "observation/wrist_image_left": self.wrist_image_key,
                        "state": "observation.state",
                        "action": "action",
                        "prompt": "task",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[droid_realworld_policy.DroidRealWorldInputs(model_type=model_config.model_type)],
            outputs=[droid_realworld_policy.DroidRealWorldOutputs()],
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=ModelTransformFactory()(model_config),
            action_sequence_keys=("action",),
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0FASTConfig) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 2
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable wandb logging.
    wandb_enabled: bool = True

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def data_assets_dir(self) -> pathlib.Path:
        """Directory with this config's dataset assets (norm_stats.json, action_vocab.json)."""
        data_config = self.data.create(self.assets_dirs, self.model)
        if data_config.asset_id is None:
            raise ValueError("Asset id is required.")
        return pathlib.Path(str(self.data.assets_dir(self.assets_dirs) / data_config.asset_id)).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")


# Joint training of MG-Select* (Sec. 3.3, Appendix A): text / state / text+state dropout of 10% each.
JOINT_DROPOUT = {"text_dropout_p": 0.1, "state_dropout_p": 0.1, "text_state_dropout_p": 0.1}


def _with_joint_variant(config: TrainConfig, dropout: dict[str, float] | None = None) -> list[TrainConfig]:
    """Returns the standard fine-tuning config and its joint-training variant `<name>_joint`."""
    assert isinstance(config.model, pi0_fast.Pi0FASTConfig)
    joint = dataclasses.replace(
        config, name=f"{config.name}_joint", model=dataclasses.replace(config.model, **(dropout or JOINT_DROPOUT))
    )
    return [config, joint]


def _robocasa(num_demos: int, num_train_steps: int) -> TrainConfig:
    return TrainConfig(
        name=f"pi0_fast_robocasa_{num_demos}demos",
        model=pi0_fast.Pi0FASTConfig(
            action_dim=12,
            action_horizon=16,
            max_token_len=180,
            # All data scales use the action vocabulary of the 300-demo dataset (a superset), as in the paper.
            action_vocab_path="./assets/robocasa_300demos/action_vocab.json",
        ),
        data=LeRobotRobocasaDataConfig(
            repo_id=f"lerobot_robocasa/robocasa_kitchen_24tasks_{num_demos}demos",
            # Norm stats and the action vocabulary live in assets/robocasa_<N>demos, shared by both variants.
            assets=AssetsConfig(assets_dir="./assets", asset_id=f"robocasa_{num_demos}demos"),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(PI0_FAST_BASE),
        batch_size=64,
        num_workers=16,
        num_train_steps=num_train_steps,
    )


# Use `get_config` if you need to get a config by name in your code.
_CONFIGS = [
    #
    # MG-Select fine-tuning configs. Each `<name>` is standard fine-tuning (the base model of MG-Select) and
    # `<name>_joint` is joint training with condition dropout (MG-Select*). Hyperparameters follow Appendix A of the
    # paper: AdamW with a cosine schedule (1k warmup steps, peak 2.5e-5, decay to 2.5e-6 over 30k steps), and the
    # training steps, global batch size and action horizon of Table 7.
    #
    # RoboCasa (24 atomic tasks, 30 / 100 / 300 demos per task).
    *_with_joint_variant(_robocasa(30, num_train_steps=3_000)),
    *_with_joint_variant(_robocasa(100, num_train_steps=5_000)),
    *_with_joint_variant(_robocasa(300, num_train_steps=20_000)),
    # LIBERO (four suites, trained jointly).
    *_with_joint_variant(
        TrainConfig(
            name="pi0_fast_libero",
            model=pi0_fast.Pi0FASTConfig(action_dim=7, action_horizon=10, max_token_len=180),
            data=LeRobotLiberoDataConfig(
                repo_id="physical-intelligence/libero",
                assets=AssetsConfig(assets_dir="./assets", asset_id="libero"),
                base_config=DataConfig(prompt_from_task=True),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(PI0_FAST_BASE),
            batch_size=32,
            num_workers=8,
            num_train_steps=10_000,
        )
    ),
    # BridgeData V2, evaluated on SIMPLER-WidowX.
    *_with_joint_variant(
        TrainConfig(
            name="pi0_fast_bridge",
            model=pi0_fast.Pi0FASTConfig(action_dim=7, action_horizon=5, max_token_len=180),
            data=LeRobotBridgeDataConfig(
                repo_id="IPEC-COMMUNITY/bridge_orig_lerobot",
                assets=AssetsConfig(assets_dir="./assets", asset_id="bridge"),
                base_config=DataConfig(prompt_from_task=True),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(PI0_FAST_BASE),
            batch_size=64,
            num_workers=16,
            num_train_steps=10_000,
        ),
        # Joint training drops only the state on SIMPLER-WidowX.
        dropout={"state_dropout_p": 0.1},
    ),
    # Real-world Franka (DROID setup): fine-tuning π0-FAST-DROID on teleoperated pick-and-place demonstrations.
    *_with_joint_variant(
        TrainConfig(
            name="pi0_fast_droid_finetune",
            model=pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=10, max_token_len=180),
            data=LeRobotDroidRealWorldDataConfig(
                repo_id="lerobot_realworld_pnp_joint_position",
                assets=AssetsConfig(assets_dir="./assets", asset_id="droid_finetune"),
                base_config=DataConfig(prompt_from_task=True),
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(PI0_FAST_DROID),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=300, peak_lr=1e-5, decay_steps=30_000, decay_lr=1e-6
            ),
            batch_size=64,
            num_workers=16,
            num_train_steps=10_000,
        )
    ),
    #
    # Inference only: π0-FAST-DROID as released (out-of-distribution real-world experiments, no fine-tuning).
    # Serve it with `--policy.dir=gs://openpi-assets/checkpoints/pi0_fast_droid`.
    #
    TrainConfig(
        name="pi0_fast_droid",
        model=pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(action_dim=model.action_dim, model_type=ModelType.PI0_FAST)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(prompt_from_task=True),
        ),
    ),
    #
    # Debugging config (fake data, tiny π0 model), used by the tests.
    #
    TrainConfig(
        name="debug",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        save_interval=100,
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
]

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
