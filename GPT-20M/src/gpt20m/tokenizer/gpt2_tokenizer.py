"""Turning text into token IDs and back.

A model works on numbers, not text. GPT-2's byte-pair encoding (BPE) splits text
into pieces ("tokens"), often whole words or parts of words, and gives each one a
fixed ID. The encoding comes from ``tiktoken``; nothing is trained here.
"""

from collections.abc import Sequence

import tiktoken

DEFAULT_ENCODING_NAME = "gpt2"
ENDOFTEXT_TOKEN = "<|endoftext|>"
VOCAB_SIZE = 50_257


class GPT2Tokenizer:
    """Wrapper around tiktoken's GPT-2 BPE encoding with explicit validation.

    The vocabulary size is fixed at 50,257 for the standard GPT-2 encoding,
    including the ``<|endoftext|>`` special token at ID 50,256.
    """

    def __init__(self, encoding_name: str = DEFAULT_ENCODING_NAME) -> None:
        if not isinstance(encoding_name, str) or not encoding_name.strip():
            raise ValueError("encoding_name must be a non-empty string.")
        self._encoding_name = encoding_name
        self._encoding = tiktoken.get_encoding(encoding_name)

    @property
    def encoding_name(self) -> str:
        """Name of the underlying tiktoken encoding."""
        return self._encoding_name

    @property
    def vocab_size(self) -> int:
        """Total number of tokens in the vocabulary."""
        return self._encoding.n_vocab

    @property
    def eot_token_id(self) -> int:
        """Token ID for the ``<|endoftext|>`` boundary token."""
        return self._encoding.eot_token

    def encode(self, text: str, *, allow_special: bool = False) -> list[int]:
        """Encode a string into a list of token IDs.

        Args:
            text: Input text to tokenize.
            allow_special: When True, allow the ``<|endoftext|>`` special token
                to be encoded as its special token ID. When False, encountering
                any special token raises ``ValueError``.

        Returns:
            List of integer token IDs.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}.")

        allowed: set[str] = {ENDOFTEXT_TOKEN} if allow_special else set()
        return self._encoding.encode(text, allowed_special=allowed)

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode a sequence of token IDs back into a string.

        Args:
            token_ids: Sequence of integer token IDs in ``[0, vocab_size)``.

        Returns:
            Decoded UTF-8 string.
        """
        validated: list[int] = []
        for idx, token_id in enumerate(token_ids):
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError(
                    f"token_ids[{idx}] must be an int, got {type(token_id).__name__}."
                )
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(
                    f"token_ids[{idx}]={token_id} is out of range "
                    f"[0, {self.vocab_size})."
                )
            validated.append(token_id)

        if not validated:
            return ""
        return self._encoding.decode(validated)

    def encode_documents(
        self,
        documents: Sequence[str],
        *,
        add_eot: bool = True,
        allow_special: bool = False,
    ) -> list[int]:
        """Tokenize multiple documents into one contiguous token stream.

        Args:
            documents: Sequence of document strings.
            add_eot: Append ``eot_token_id`` after each document to mark boundaries.
            allow_special: Whether to permit ``<|endoftext|>`` inside document text.

        Returns:
            Combined list of token IDs.

        Raises:
            TypeError: If ``documents`` is a single string. A string is also a
                sequence, so each letter would be treated as its own document.
        """
        if isinstance(documents, str):
            raise TypeError("documents must be a sequence of strings, not one str.")

        tokens: list[int] = []
        for doc in documents:
            tokens.extend(self.encode(doc, allow_special=allow_special))
            if add_eot:
                tokens.append(self.eot_token_id)
        return tokens
