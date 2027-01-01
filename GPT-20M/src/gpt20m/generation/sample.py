"""Writing text: guess a token, add it, repeat."""

import torch

from gpt20m.model import GPT
from gpt20m.validation import require_positive_int


def choose_token(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Pick the next token ID from a ``(vocab_size,)`` tensor of scores.

    Args:
        logits: Score for every token.
        temperature: 0 always takes the best token (greedy). Below 1 is safer,
            above 1 more varied.
        top_k: Keep only the ``k`` best tokens.
        top_p: Keep the fewest best tokens whose probabilities add up to ``p``.
        generator: CPU random generator, for repeatable sampling.
    """
    if temperature < 0:
        raise ValueError("temperature must be >= 0.")
    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1].")
    logits = logits.detach().float().cpu()
    if temperature == 0:
        return int(logits.argmax())

    # Sorted best first, so both filters simply cut off the tail.
    values, ids = torch.sort(logits / temperature, descending=True)
    if top_k is not None:
        require_positive_int("top_k", top_k)
        values, ids = values[:top_k], ids[:top_k]
    probabilities = torch.softmax(values, dim=-1)
    if top_p is not None:
        # Keep a token while the total *before* it is still under p.
        before = probabilities.cumsum(dim=-1) - probabilities
        probabilities = probabilities * (before < top_p)
    # multinomial treats the inputs as relative weights.
    choice = torch.multinomial(probabilities, 1, generator=generator)
    return int(ids[choice])


@torch.no_grad()
def generate(
    model: GPT,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_id: int | None = None,
    seed: int | None = None,
) -> list[int]:
    """Return the new token IDs that follow ``prompt_ids``.

    Stops after ``max_new_tokens``, or when ``eos_id`` is produced (not returned).
    Only the latest ``context_length`` tokens are shown to the model.
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty.")
    require_positive_int("max_new_tokens", max_new_tokens)
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        window = torch.tensor([ids[-model.config.context_length :]], device=device)
        token = choose_token(
            model(window)[0, -1],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
        )
        if token == eos_id:
            break
        ids.append(token)

    model.train(was_training)
    return ids[len(prompt_ids) :]
