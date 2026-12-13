import numpy as np
import pytest

from openpi_client import mg_select

END = mg_select.ACTION_END_TOKEN


def _tokens(n_action_tokens: int, total: int = 16) -> np.ndarray:
    """3 prefix tokens ("Action: "), n action tokens, "|", then padding."""
    seq = [1, 2, 3] + [100 + i for i in range(n_action_tokens)] + [END]
    return np.asarray(seq + [0] * (total - len(seq)))


def test_aggregate_first_k_skips_prefix_and_stops_at_end():
    tokens = np.stack([_tokens(6), _tokens(2)])[:, None]  # (N=2, B=1, T)
    scores = np.ones_like(tokens, dtype=np.float32)
    agg = mg_select.aggregate_scores(tokens, scores, aggregation="first5")
    # Candidate 0 has 6 action tokens (first 5 count); candidate 1 has 2 before "|".
    np.testing.assert_allclose(agg[:, 0], [5.0, 2.0])

    agg = mg_select.aggregate_scores(tokens, scores, aggregation="sum")
    np.testing.assert_allclose(agg[:, 0], [6.0, 2.0])
    agg = mg_select.aggregate_scores(tokens, scores, aggregation="avg")
    np.testing.assert_allclose(agg[:, 0], [1.0, 1.0])

    # RoboCasa skips 5 more constant tokens.
    agg = mg_select.aggregate_scores(tokens, scores, aggregation="first1", skip_tokens=8)
    np.testing.assert_allclose(agg[:, 0], [1.0, 0.0])

    with pytest.raises(ValueError, match="aggregation"):
        mg_select.aggregate_scores(tokens, scores, aggregation="median")


def test_select_best_of_n_picks_highest_score_per_env():
    n, b, h, d = 3, 2, 4, 2
    tokens = np.broadcast_to(_tokens(6), (n, b, 16)).copy()
    scores = np.zeros((n, b, 16), dtype=np.float32)
    scores[1, 0, 3] = 1.0  # env 0 prefers candidate 1
    scores[2, 1, 4] = 1.0  # env 1 prefers candidate 2
    actions = np.arange(1, n * b * h * d + 1, dtype=np.float32).reshape(n, b, h, d)

    best_actions, best_indices, agg = mg_select.select_best_of_n(actions, tokens, scores, aggregation="first5")
    np.testing.assert_array_equal(best_indices, [1, 2])
    np.testing.assert_array_equal(best_actions[0], actions[1, 0])
    np.testing.assert_array_equal(best_actions[1], actions[2, 1])
    assert agg.shape == (n, b)


def test_select_best_of_n_skips_failed_decodes():
    n, b, h, d = 3, 1, 2, 2
    tokens = np.broadcast_to(_tokens(6), (n, b, 16)).copy()
    scores = np.zeros((n, b, 16), dtype=np.float32)
    scores[0, 0, 3], scores[1, 0, 3] = 2.0, 1.0
    actions = np.ones((n, b, h, d), dtype=np.float32)
    actions[0] = 0.0  # the best-scoring candidate failed to decode

    _, best_indices, _ = mg_select.select_best_of_n(actions, tokens, scores, aggregation="first5")
    assert best_indices[0] == 1

    actions[:] = 0.0  # all failed: a zero action is returned
    best_actions, _, _ = mg_select.select_best_of_n(actions, tokens, scores, aggregation="first5")
    np.testing.assert_array_equal(best_actions, np.zeros((b, h, d)))
