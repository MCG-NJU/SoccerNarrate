# LLM-as-a-Judge Event Evaluation

This folder contains scripts for evaluating whether generated soccer commentary mentions SoccerNet key events at the right time.

## Main Script

Use `soccernet_vtt_event_mentions.py` to evaluate VTT outputs from SoccerNarrate-Eval inference:

```bash
export QWEN_API_URL="http://localhost:8000/v1/chat/completions"
export QWEN_API_KEY="your_api_key"

python eval/llm_as_a_judge/soccernet_vtt_event_mentions.py \
  --infer-root streaming-vlm/streaming_vlm/inference/infer_test/streamingvlm_all/test \
  --labels-root /path/to/SoccerNet-label \
  --num-workers 64 \
  --out-dir eval/llm_as_a_judge/results
```

## Reproducing Table 2

Use **`paper_table2`** in `<out-dir>/<model>/sliding_window_event_mentions_summary.json`
or `models[i].paper_table2` in `<out-dir>/summary_index.json`. JSON scores are fractions;
the `table2_14` line prints percentages in **Class / Overall** order. Human ASR summaries
include the same block. The original `overall`, `macro_avg` and `per_label` fields are
17-class diagnostics; `temporal_precision` and `temporal_f1` are not Table 2 scores.

The defaults are 30-second windows, 15-second stride, 15-second matching tolerance,
visible events and no review grace. Window construction retains all 17 SoccerNet labels.
The default negative-window judge (`binary3`) and Table 2 use **14 classes**: Corner,
Direct free-kick, Foul, Goal, Indirect free-kick, Offside, Penalty, Red card, Shots off
target, Shots on target, Substitution, Yellow card, `Yellow->red card` and Ball out of
play. Only Clearance, Kick-off and Throw-in are excluded from the scores.

For each class, `N` is the number of GT events and `H` counts events with a same-class
mention within tolerance. `FP` is the sum of off-time and absent-class **mentions** in
negative windows (`fp_off_mentions` + `fp_abs_mentions`), not the number of windows.

- `R = H/N`, `P = H/(H + FP)`, `F1 = 2PR/(P + R)`.
- **Class**: average each metric separately, including zero-hit classes. On partial splits,
  recall needs GT, precision needs `H + FP > 0`, and F1 needs both. Undefined scores and
  empty averages are stored as zero.
- **Overall**: sum the counts across all 14 classes first, then apply the same formulas.

## Refresh a saved VTT evaluation offline

Use the same roots and output directory as the original run. This reads the saved
`<out-dir>/<model>/sliding_window_event_mentions.jsonl` and SoccerNet labels, reuses
the saved configuration when available, and rewrites only the summary and index.
It does not call the judge, fill missing judgments or modify the JSONL.

```bash
python3 -B eval/llm_as_a_judge/soccernet_vtt_event_mentions.py \
  --resummarize-only \
  --infer-root streaming-vlm/streaming_vlm/inference/infer_test/streamingvlm_all/test \
  --labels-root /path/to/SoccerNet-label \
  --out-dir eval/llm_as_a_judge/results
```
