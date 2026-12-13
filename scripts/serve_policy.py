import dataclasses
import logging
import socket
from typing import Literal

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_fast_robocasa_100demos_joint").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_fast_robocasa_100demos_joint/my_exp/5000").
    dir: str

    # Number of candidate actions N sampled per step (they share one prefill). N=1 with temperature=0 is greedy.
    best_of_n: int = 1
    # Sampling temperature of the policy distribution P.
    temperature: float = 0.0
    top_p: float = 1.0
    # Confidence used to rank the N candidates. The server returns per-token scores and the client selects.
    #   none:      no extra score; "log_probs" are always returned (likelihood Best-of-N).
    #   uniform:   KL(U || P) over the action vocabulary (uniform-KL Best-of-N).
    #   text / state / text+state: MG-Select, KL(Q || P) with the condition-masking distribution Q.
    reference: Literal["none", "uniform", "text", "state", "text+state"] = "none"
    # Regularization temperature tau_reg of Q (MG-Select only; defaults to `temperature`).
    ref_temperature: float | None = None


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    policy: Checkpoint

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a
    # default prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False
    # Seed of the policy's sampling RNG.
    seed: int | None = None


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    return _policy_config.create_trained_policy(
        _config.get_config(args.policy.config),
        args.policy.dir,
        default_prompt=args.default_prompt,
        rng=args.seed,
        sample_kwargs={
            "best_of_n": args.policy.best_of_n,
            "temperature": args.policy.temperature,
            "top_p": args.policy.top_p,
            "reference": args.policy.reference,
            "ref_temperature": args.policy.ref_temperature,
        },
    )


def main(args: Args) -> None:
    p = args.policy
    if p.reference in _policy.MG_SELECT_MASK_MODES:
        tau_reg = p.ref_temperature if p.ref_temperature is not None else p.temperature
        reference = f"{p.reference} (MG-Select), tau_reg={tau_reg}"
    else:
        reference = p.reference
    logging.info(
        "Sampling: config=%s best_of_n=%d temperature=%s top_p=%s reference=%s seed=%s",
        p.config,
        p.best_of_n,
        p.temperature,
        p.top_p,
        reference,
        args.seed,
    )
    policy = create_policy(args)
    policy_metadata = {
        **policy.metadata,
        "action_horizon": _config.get_config(args.policy.config).model.action_horizon,
        "best_of_n": args.policy.best_of_n,
        "reference": args.policy.reference,
    }

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
