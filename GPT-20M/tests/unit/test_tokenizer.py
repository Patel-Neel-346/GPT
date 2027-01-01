"""Unit tests for the GPT-2 tiktoken wrapper."""

import pytest

from gpt20m.tokenizer import (
    DEFAULT_ENCODING_NAME,
    ENDOFTEXT_TOKEN,
    VOCAB_SIZE,
    GPT2Tokenizer,
)


@pytest.fixture(scope="module")
def tokenizer() -> GPT2Tokenizer:
    return GPT2Tokenizer()


@pytest.mark.unit
def test_default_metadata(tokenizer: GPT2Tokenizer) -> None:
    assert tokenizer.encoding_name == DEFAULT_ENCODING_NAME
    assert tokenizer.vocab_size == VOCAB_SIZE
    assert tokenizer.vocab_size == 50_257
    assert tokenizer.eot_token_id == 50_256


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    [
        "",
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "Numbers: 0 1 2 3 42 1024\nNewlines\tand tabs.",
        "Unicode test: café, naïve, 你好, 🚀",
    ],
)
def test_round_trip_encode_decode(tokenizer: GPT2Tokenizer, text: str) -> None:
    token_ids = tokenizer.encode(text)
    assert isinstance(token_ids, list)
    assert all(isinstance(tok, int) for tok in token_ids)
    assert tokenizer.decode(token_ids) == text


@pytest.mark.unit
def test_special_token_disallowed_by_default(tokenizer: GPT2Tokenizer) -> None:
    with pytest.raises(ValueError, match="special token"):
        tokenizer.encode(f"Hello {ENDOFTEXT_TOKEN} world")


@pytest.mark.unit
def test_special_token_allowed_when_requested(tokenizer: GPT2Tokenizer) -> None:
    tokens = tokenizer.encode(f"Hello {ENDOFTEXT_TOKEN} world", allow_special=True)
    assert tokenizer.eot_token_id in tokens
    assert tokenizer.decode(tokens) == f"Hello {ENDOFTEXT_TOKEN} world"


@pytest.mark.unit
def test_encode_documents_with_and_without_eot(tokenizer: GPT2Tokenizer) -> None:
    docs = ["First doc.", "Second doc."]
    with_eot = tokenizer.encode_documents(docs, add_eot=True)
    assert with_eot.count(tokenizer.eot_token_id) == 2
    assert with_eot[-1] == tokenizer.eot_token_id

    without_eot = tokenizer.encode_documents(docs, add_eot=False)
    assert tokenizer.eot_token_id not in without_eot
    assert tokenizer.decode(without_eot) == "First doc.Second doc."


@pytest.mark.unit
def test_invalid_inputs_raise_explicit_errors(tokenizer: GPT2Tokenizer) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        GPT2Tokenizer("")

    with pytest.raises(TypeError, match="str"):
        tokenizer.encode(123)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="int"):
        tokenizer.decode([True])

    with pytest.raises(TypeError, match="int"):
        tokenizer.decode(["10"])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="out of range"):
        tokenizer.decode([-1])

    with pytest.raises(ValueError, match="out of range"):
        tokenizer.decode([VOCAB_SIZE])


@pytest.mark.unit
def test_encode_documents_rejects_single_string(tokenizer: GPT2Tokenizer) -> None:
    # A str is itself a sequence, so it would be tokenized letter by letter.
    with pytest.raises(TypeError, match="sequence of strings"):
        tokenizer.encode_documents("hello")
