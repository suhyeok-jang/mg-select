"""Client-side Best-of-N selection for MG-Select and its baselines.

The policy server (serve_policy.py with --policy.best-of-n N) returns, for N candidate action chunks of B
environments:
    "actions":       (N, B, H, D) decoded action chunks
    "action_tokens": (N, B, T)    sampled tokens ("Action: " + FAST tokens + "|" + EOS, then padding)
    "log_probs":     (N, B, T)    log P of every sampled token (likelihood Best-of-N)
    "kl_divs":       (N, B, T)    token-level confidence, KL(Q || P) for MG-Select or KL(U || P) for uniform-KL
This module aggregates the token-level scores into one score per candidate and picks the argmax.
"""

from __future__ import annotations

import logging

import numpy as np

# PaliGemma token id of "|", which closes the FAST action tokens.
ACTION_END_TOKEN = 235371

# Number of decoded tokens before the first informative action token: 3 for "Action: ". On RoboCasa the first 5 FAST
# tokens are always the same (they encode the base motion and control mode, which are constant in the 24 tasks), so the
# paper skips 3 + 5 = 8 tokens there.
DEFAULT_SKIP_TOKENS = 3
ROBOCASA_SKIP_TOKENS = 8


def aggregate_scores(
    action_tokens: np.ndarray, token_scores: np.ndarray, *, aggregation: str, skip_tokens: int = DEFAULT_SKIP_TOKENS
) -> np.ndarray:
    """Aggregates (N, B, T) token-level scores over the action tokens into (N, B) candidate scores.

    aggregation:
        "first<k>": sum over the first k action tokens (the paper uses first5 on every benchmark; Appendix D.2 also
                    reports first1 on SIMPLER-WidowX)
        "sum":      sum over all action tokens
        "avg":      mean over all action tokens
    Tokens from the closing "|" on are excluded.
    """
    if action_tokens.ndim != 3 or token_scores.shape != action_tokens.shape:
        raise ValueError(f"Expected (N, B, T) arrays, got {action_tokens.shape} and {token_scores.shape}")
    T = action_tokens.shape[-1]

    is_end = action_tokens == ACTION_END_TOKEN
    action_end = np.where(np.any(is_end, axis=-1), np.argmax(is_end, axis=-1), T)  # (N, B)
    indices = np.arange(T)
    mask = (indices[None, None, :] >= skip_tokens) & (indices[None, None, :] < action_end[..., None])
    masked = np.where(mask, token_scores, 0)

    if aggregation == "sum":
        return masked.sum(axis=-1)
    if aggregation == "avg":
        return masked.sum(axis=-1) / np.clip(action_end - skip_tokens, 1, T)
    if aggregation.startswith("first") and aggregation[len("first") :].isdigit():
        k = int(aggregation[len("first") :])
        return masked[..., skip_tokens : skip_tokens + k].sum(axis=-1)
    raise ValueError(f"Unknown aggregation: {aggregation!r}")


def select_best_of_n(
    actions: np.ndarray,
    action_tokens: np.ndarray,
    token_scores: np.ndarray,
    *,
    aggregation: str = "first5",
    skip_tokens: int = DEFAULT_SKIP_TOKENS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Selects the highest-scoring candidate per environment.

    Args:
        actions: (N, B, H, D) candidate action chunks.
        action_tokens: (N, B, T) sampled tokens.
        token_scores: (N, B, T) token-level scores; higher is more confident ("kl_divs" or "log_probs").

    Returns:
        best_actions (B, H, D), best_indices (B,), scores (N, B). Candidates that failed to decode (all-zero actions)
        are skipped; if all N failed, a zero action is returned.
    """
    if actions.ndim != 4:
        raise ValueError(f"Expected (N, B, H, D) actions, got {actions.shape}; serve the policy with best_of_n > 1.")
    scores = aggregate_scores(action_tokens, token_scores, aggregation=aggregation, skip_tokens=skip_tokens)

    best_actions, best_indices = [], []
    for b in range(scores.shape[1]):
        batch_scores = scores[:, b].copy()
        best_index = int(np.argmax(batch_scores))
        while np.all(actions[best_index, b] == 0):
            batch_scores[best_index] = -np.inf
            if np.all(np.isneginf(batch_scores)):
                logging.warning(f"All sampled actions are zero for environment {b}. Using a zero action.")
                break
            best_index = int(np.argmax(batch_scores))
        best_actions.append(actions[best_index, b])
        best_indices.append(best_index)
    return np.stack(best_actions), np.asarray(best_indices), scores
