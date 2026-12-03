# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category: data-processing
- Reference row: qwen3-4b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @ShenJun93
- Branch of the public fork that holds the final code: opt-hf-fused-native (planned; not yet published)

## What changed and why

Raw-text preparation previously tokenized documents, then scanned the tokenized dataset again to reject invalid rows. We fuse these operations into one batched map. For compatible standard Hugging Face fast tokenizers, the Rust backend encodes batches without unused offset calculation; custom tokenizers, instance-level method overrides and other backends retain scalar encoding. EOS, document order, token IDs and packing are preserved.

## Result

3,733.2 to 5,174.1 input rows/s (+38.60%) on an NVIDIA RTX PRO 6000 host, with 16 pinned CPU workers, the whole pinned FineWeb-Edu sample-10BT, 3 cold measured launches per side and one discarded warm-up per side. The sole point, whole sample, passed inputs, batch digests, cold launches and whole launch checks. The GPU was not used for computation. Original official result: competition/results/result.json.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Estimated cold command runtime including model and data fetch: 1.12 minutes (measured on the predecessor revision). Use the official Halo container and the same hardware and CPU pinning.

## What it builds on

[Halo](https://github.com/whitecircle/halo), [Tokenizers](https://github.com/huggingface/tokenizers), and [Transformers](https://github.com/huggingface/transformers). No new dependency or benchmark-kit modification.

## Limits

Raw-text preparation only; no training-step speedup claimed. Native path is gated to compatible standard fast tokenizers, with scalar fallback. Chat and VLM paths are unchanged. Scalar equivalence was additionally tested across several pinned standard tokenizer implementations; arbitrary tokenizer and end-to-end VLM compatibility are not established.

## Acknowledgment

Rules read and accepted by: pending participant acknowledgment.
