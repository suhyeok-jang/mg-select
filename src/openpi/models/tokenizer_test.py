import numpy as np

from openpi.models import tokenizer as _tokenizer


def test_tokenize():
    tokenizer = _tokenizer.PaligemmaTokenizer(max_len=10)
    tokens, masks = tokenizer.tokenize("Hello, world!")

    assert tokens.shape == (10,)
    assert masks.shape == (10,)


def test_fast_tokenizer():
    prompt = "Hello, world!"
    state = np.random.rand(5).astype(np.float32)
    action = np.random.rand(3, 2).astype(np.float32)
    tokenizer = _tokenizer.FASTTokenizer(max_len=256)
    tokens, token_masks, ar_masks, loss_masks = tokenizer.tokenize(prompt, state, action)

    assert tokens.shape == (256,)
    assert token_masks.shape == (256,)
    assert ar_masks.shape == (256,)
    assert loss_masks.shape == (256,)

    act, valid = tokenizer.extract_actions(tokens, 3, 2)
    assert act.shape == (3, 2)


def test_fast_tokenizer_condition_masking():
    prompt = "pick up the cup"
    state = np.linspace(-1, 1, 4).astype(np.float32)
    tokenizer = _tokenizer.FASTTokenizer(max_len=128)
    pg = tokenizer._paligemma_tokenizer  # noqa: SLF001

    def prefix_text(tokens, ar_mask, mask):
        # The prefix is the bidirectional part of the valid tokens.
        return pg.decode(tokens[mask & (ar_mask == 0)].tolist())

    full = tokenizer.tokenize(prompt, state, None)
    assert prompt in prefix_text(full[0], full[2], full[1])
    for mode, has_text, has_state in [("text", False, True), ("state", True, False), ("text+state", False, False)]:
        tokens, mask, ar_mask, _ = tokenizer.tokenize_condition_masked(prompt, state, mode)
        text = prefix_text(tokens, ar_mask, mask)
        assert text.startswith("Task: ")
        assert (prompt in text) == has_text, (mode, text)
        assert (text.split("State: ")[1].strip(" ;\n") != "") == has_state, (mode, text)

    # Condition dropout at training time: p=1 always drops the text.
    tokens, mask, ar_mask, _ = tokenizer.tokenize(prompt, state, np.zeros((2, 3), np.float32), drop_text_p=1.0)
    assert prompt not in prefix_text(tokens, ar_mask, mask)
