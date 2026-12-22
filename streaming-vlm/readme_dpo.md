# DPO Training Notes

This directory includes a lightweight DPO training path for StreamingVLM-style streaming commentary. It does not depend on `trl`; `train_dpo.py` computes the DPO objective directly from chosen/rejected JSONL samples.

## Data Format

The DPO dataset reader is `streaming_vlm/data/lmm_dataset_dpo.py`. Each sample provides a shared history plus two candidate continuations:

- `prefix_text_tokens`: previous commentary context.
- `prefix_video_secs`: optional video seconds before the preference window.
- `chunk_video_secs`: video seconds for the supervised preference window.
- `chosen_steps` and `rejected_steps`: word lists for the preferred and dispreferred continuations.
- `meta.video_path`: path to the source match video.

Only assistant tokens inside the current chunk are used for the DPO loss; prefix tokens are masked.

## Run

Single-node and multi-node runs use the same launcher:

```bash
cd streaming-vlm
export DATASET_PATH="$(pwd)/../data"
export PRETRAINED_MODEL_NAME_OR_PATH="/path/to/sft/checkpoint"
export REF_MODEL_NAME_OR_PATH="/path/to/reference/checkpoint"  # optional
export BETA=0.1
export LENGTH_NORM=False
export NLL_WEIGHT=0.5
export LEARNING_RATE=1e-6
bash tools/multi_nodes_dpo.sh
```

The launcher calls `tools/dpo.sh`, which can also be run directly on one node. Both use `scripts/zero3.json` by default; set `DEEPSPEED_CONFIG` to use another config. For multi-node training, edit the `IP_LIST` array in `tools/multi_nodes_dpo.sh` and use a shared output directory. Training publishes the model and processor together in `<output_dir>/final/`. ZeRO-3 must gather model weights on save.

## Useful Options

- `BETA`: DPO temperature coefficient.
- `LENGTH_NORM` (default `False`): the DPO margin uses summed log probabilities. Set to `True` to normalize each branch by its supervised token count.
- `NLL_WEIGHT` (default `0.5`): `loss = dpo_loss + NLL_WEIGHT * nll_loss`. The anchor is the batch mean of each chosen response's negative mean token log probability (including supervised EOS), independent of `LENGTH_NORM`. Set to `0` for plain DPO.
- `FORCE_QWENVL_VIDEO_READER=cached_torchcodec` (optional): reuse the last movie's frame index per data-loader worker. Requires TorchCodec; otherwise the default reader is unchanged.
- `INCLUDE_PREFIX_VIDEO`: include or skip prefix video seconds in the visual context.
- `TEXT_SINK` and `TEXT_SLIDING_WINDOW`: control previous-text truncation.
