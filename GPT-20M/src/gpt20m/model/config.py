"""The numbers that define the model's size."""

from dataclasses import dataclass, fields

from gpt20m.validation import require_positive_int, require_probability


@dataclass(frozen=True)
class GPTConfig:
    """Model settings. The defaults give about 20 million parameters.

    Attributes:
        vocab_size: Number of tokens (GPT-2 has 50,257).
        context_length: Longest sequence the model can read.
        d_model: Size of each token vector.
        n_heads: Attention heads per block. Must divide ``d_model``.
        n_layers: Number of Transformer blocks.
        ffn_dim: Hidden size of the feed-forward network.
        dropout: Share of values zeroed during training.
        tie_weights: Let the output layer reuse the token embedding table.
    """

    vocab_size: int = 50_257
    context_length: int = 512
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 9
    ffn_dim: int = 1024
    dropout: float = 0.1
    tie_weights: bool = True

    def __post_init__(self) -> None:
        for field in fields(self):
            if field.name not in ("dropout", "tie_weights"):
                require_positive_int(field.name, getattr(self, field.name))
        require_probability("dropout", self.dropout)
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"n_heads ({self.n_heads})."
            )
