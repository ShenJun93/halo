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
from halo.data.preprocessed.tokenization import _fused_raw_text_processor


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
