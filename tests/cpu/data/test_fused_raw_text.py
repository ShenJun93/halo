"""Equivalence of a fused raw-text map with the original scalar map and filter."""
from types import SimpleNamespace

import pytest
from datasets import Dataset, Features, List, Value
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.tokenization import _can_use_native_text_batch, _fused_raw_text_processor


@pytest.mark.parametrize("append_eos", [False, True])
@pytest.mark.parametrize("pack_sequences", [False, True])
@pytest.mark.parametrize("max_length", [1, 8])
@pytest.mark.parametrize("with_eos", [False, True])
@pytest.mark.parametrize("workers", [None, 2])
def test_fusion(append_eos, pack_sequences, max_length, with_eos, workers):
    raw = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "hello": 2, "world": 3}, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", eos_token="[EOS]" if with_eos else None)
    config = SimpleNamespace(max_length=max_length, text_field="body", append_eos=append_eos, pack_sequences=pack_sequences)
    dataset = Dataset.from_dict({"body": ["", None, "", None, "hello world", " ", "hello " * 20, "[EOS]", "world"]})
    scalar = build_text_row_processor(tok, max_length, "body", append_eos, not pack_sequences)
    expected = [scalar(row) for row in dataset]
    expected = [row for row in expected if is_valid_example(row)]
    actual = dataset.map(
        _fused_raw_text_processor(tok, config), batched=True, batch_size=2, num_proc=workers,
        remove_columns=dataset.column_names,
        features=Features({"input_ids": List(Value("int32")), "attention_mask": List(Value("int8"))}),
    )
    assert list(actual) == expected


@pytest.mark.parametrize("split_special_tokens", [False, True])
def test_native_batch_matches_standard_hf(split_special_tokens):
    raw = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "hello": 2}, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="[UNK]", eos_token="[EOS]",
        split_special_tokens=split_special_tokens,
    )
    assert _can_use_native_text_batch(tok)
    config = SimpleNamespace(max_length=8, text_field="text", append_eos=True, pack_sequences=False)
    texts = ["hello", "[EOS] hello", "a\n??", " ", "", None, "hello " * 20]
    scalar = build_text_row_processor(tok, 8)
    expected = [row for text in texts if is_valid_example(row := scalar({"text": text}))]
    # Pre-existing backend padding/truncation must be cleared as the HF call would.
    tok.backend_tokenizer.enable_padding(length=16)
    tok.backend_tokenizer.enable_truncation(max_length=2)
    actual = _fused_raw_text_processor(tok, config)({"text": texts})
    assert actual == {key: [row[key] for row in expected] for key in expected[0]}


def test_custom_fast_tokenizer_uses_fallback():
    class Custom(PreTrainedTokenizerFast):
        pass

    raw = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok = Custom(tokenizer_object=raw, unk_token="[UNK]")
    assert not _can_use_native_text_batch(tok)


def test_instance_encode_override_preserves_scalar_behavior():
    raw = Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1, "hello": 2, "world": 3}, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", eos_token="[EOS]")
    assert _can_use_native_text_batch(tok)
    original = tok._encode_plus

    def altered(*args, **kwargs):
        result = original(*args, **kwargs)
        ids = result["input_ids"]
        if ids and isinstance(ids[0], list):
            result["input_ids"] = [[3] + row for row in ids]
        else:
            result["input_ids"] = [3] + ids
        return result

    tok._encode_plus = altered
    assert not _can_use_native_text_batch(tok)
    config = SimpleNamespace(max_length=8, text_field="text", append_eos=True, pack_sequences=False)
    texts = ["hello world", "hello", "world"]
    scalar = build_text_row_processor(tok, 8)
    expected = [scalar({"text": text}) for text in texts]
    assert expected[0]["input_ids"] == [3, 2, 3, 1]
    actual = _fused_raw_text_processor(tok, config)({"text": texts})
    assert actual == {key: [row[key] for row in expected] for key in expected[0]}
