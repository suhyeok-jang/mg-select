from openpi_client import action_chunk_broker
from openpi_client import mg_select
import pytest

from openpi.policies import droid_policy
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config

CHECKPOINT = "gs://openpi-assets/checkpoints/pi0_fast_droid"


@pytest.mark.manual
def test_infer():
    config = _config.get_config("pi0_fast_droid")
    policy = _policy_config.create_trained_policy(config, CHECKPOINT)

    result = policy.infer(droid_policy.make_droid_example())
    assert result["actions"].shape == (config.model.action_horizon, 8)


@pytest.mark.manual
@pytest.mark.parametrize("reference", ["none", "uniform", "text", "state", "text+state"])
def test_infer_best_of_n(reference: str):
    """Best-of-N with N=4: the server returns N candidates with token-level scores, and the client picks one."""
    config = _config.get_config("pi0_fast_droid")
    best_of_n = 4
    policy = _policy_config.create_trained_policy(
        config,
        CHECKPOINT,
        sample_kwargs={"best_of_n": best_of_n, "temperature": 1.0, "reference": reference},
    )

    result = policy.infer(droid_policy.make_droid_example())
    n, h = best_of_n, config.model.action_horizon
    assert result["actions"].shape == (n, 1, h, 8)
    assert result["action_tokens"].shape[:2] == (n, 1)
    assert result["log_probs"].shape == result["action_tokens"].shape
    score = "log_probs" if reference == "none" else "kl_divs"
    assert result[score].shape == result["action_tokens"].shape

    actions, indices, scores = mg_select.select_best_of_n(
        result["actions"], result["action_tokens"], result[score], aggregation="first5"
    )
    assert actions.shape == (1, h, 8)
    assert scores.shape == (n, 1)
    assert 0 <= indices[0] < n


@pytest.mark.manual
def test_broker():
    config = _config.get_config("pi0_fast_droid")
    policy = _policy_config.create_trained_policy(config, CHECKPOINT)

    broker = action_chunk_broker.ActionChunkBroker(
        policy,
        # Only execute the first half of the chunk.
        action_horizon=config.model.action_horizon // 2,
    )

    example = droid_policy.make_droid_example()
    for _ in range(config.model.action_horizon):
        outputs = broker.infer(example)
        assert outputs["actions"].shape == (8,)
