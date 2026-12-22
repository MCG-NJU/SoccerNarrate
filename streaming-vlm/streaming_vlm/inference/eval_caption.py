#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Streaming video description generation
Run example:
    python streaming_inference.py \
        --model_path Qwen/Qwen2-VL-7B-Instruct \
        --video_path demo/sources/howto_fix_laptop_mute_1080p.mp4
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import warnings
import logging
# Upstream implementation note.
warnings.filterwarnings("ignore", message=".*Unused or unrecognized kwargs.*")
# Filter specific Transformers processor warnings
transformers_logger = logging.getLogger("transformers")
transformers_logger.addFilter(lambda record: "Unused or unrecognized kwargs" not in str(record.getMessage()))
import torch, os, argparse
import json
import math
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple, Optional
from streaming_vlm.inference.inference import (
    streaming_inference, load_model_and_processor, TOTAL_VIDEO_DURATION, DEFAULT_CHUNK_DURATION,
    DEFAULT_WINDOW_SIZE, DEFAULT_TEXT_ROUND, DEFAULT_TEXT_SINK, DEFAULT_TEXT_SLIDING_WINDOW,
    DEFAULT_TEMPERATURE, DEFAULT_REPETITION_PENALTY,
)
import multiprocessing
from functools import partial
try:
    from utils.multiprocessor import local_mp
except ImportError:
    # Use a simple fallback if multiprocessor is unavailable
    import tqdm
    from concurrent.futures import ProcessPoolExecutor
    def local_mp(datums: list, func: callable, desc: str = None, num_workers=16):
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            if desc is None:
                return list(executor.map(func, datums))
            return list(tqdm.tqdm(executor.map(func, datums), total=len(datums), desc=desc))
# -----------------------------------------------------------------
# Data loading functions (from qwen3vl.py)
# -----------------------------------------------------------------
def load_goal_json(goal_json_path: str) -> Dict[str, Any]:
    with open(goal_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_prompt(prompt_path: str) -> str:
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def build_video_path(video_root: str, league: str, season: str, match: str, half: str) -> str:
    return os.path.join(video_root, league, season, match, f"{half}_720p.mkv")


def flatten_samples(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Flatten hierarchical data into a sample list; each sample contains:
    league, season, match, half, start, end, gt
    """
    rows: List[Dict[str, Any]] = []
    for league, seasons in data.items():
        for season, matches in seasons.items():
            for match, halfs in matches.items():
                for half, items in halfs.items():
                    for it in items:
                        rows.append(
                            {
                                "league": league,
                                "season": season,
                                "match": match,
                                "half": str(half),
                                "start": float(it.get("start", 0.0)),
                                "end": float(it.get("end", 0.0)),
                                "gt": (it.get("commentary") or "").strip(),
                            }
                        )
    return rows


# -----------------------------------------------------------------
# Evaluation metrics (from qwen3vl.py)
# -----------------------------------------------------------------
def tokenize(text: str) -> List[str]:
    # Simple tokenizer for mostly English text; character splitting can be used for Chinese
    return [t for t in text.strip().lower().split() if t]


def ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(0, max(0, len(tokens) - n + 1))]


def bleu_score(references: List[str], candidates: List[str], max_n: int = 4) -> float:
    """
    Simplified BLEU: compute BLEU-4 for each sentence and average the scores.
    Use add-1 smoothing.
    """
    eps = 1e-9
    scores: List[float] = []
    for ref, cand in zip(references, candidates):
        ref_toks = tokenize(ref)
        cand_toks = tokenize(cand)
        if not cand_toks:
            scores.append(0.0)
            continue

        # modified precision with add-1 smoothing
        log_p_ns: List[float] = []
        for n in range(1, max_n + 1):
            ref_counts = Counter(ngrams(ref_toks, n))
            cand_ngrams = ngrams(cand_toks, n)
            cand_counts = Counter(cand_ngrams)
            match = 0
            for ng, cnt in cand_counts.items():
                match += min(cnt, ref_counts.get(ng, 0))
            p_n = (match + 1.0) / (sum(cand_counts.values()) + 1.0)  # add-1
            log_p_ns.append(math.log(max(p_n, eps)))

        # BP
        ref_len = len(ref_toks)
        cand_len = len(cand_toks)
        if cand_len == 0:
            bp = 0.0
        elif cand_len > ref_len:
            bp = 1.0
        else:
            bp = math.exp(1 - float(ref_len) / float(cand_len))

        score = bp * math.exp(sum(log_p_ns) / max_n)
        scores.append(score)
    return float(sum(scores) / max(1, len(scores)))


def meteor_score(references: List[str], candidates: List[str]) -> float:
    """
    Simplified METEOR: compute word-level precision/recall Fmean with a higher recall weight, without stemming, synonym alignment, or fragmentation penalty.
    Fmean = (10 * P * R) / (R + 9 * P + 1e-9)
    """
    scores: List[float] = []
    for ref, cand in zip(references, candidates):
        ref_toks = tokenize(ref)
        cand_toks = tokenize(cand)
        if not cand_toks:
            scores.append(0.0)
            continue
        ref_counts = Counter(ref_toks)
        cand_counts = Counter(cand_toks)
        match = 0
        for w, c in cand_counts.items():
            match += min(c, ref_counts.get(w, 0))
        P = match / max(1, sum(cand_counts.values()))
        R = match / max(1, sum(ref_counts.values()))
        Fmean = (10.0 * P * R) / (R + 9.0 * P + 1e-9)
        scores.append(Fmean)
    return float(sum(scores) / max(1, len(scores)))


def lcs_length(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        ai = a[i - 1]
        for j in range(1, n + 1):
            if ai == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def rouge_l_score(references: List[str], candidates: List[str], beta: float = 1.2) -> float:
    """
    Follow the ROUGE-L definition and use an LCS-based F-score.
    """
    scores: List[float] = []
    for ref, cand in zip(references, candidates):
        ref_toks = tokenize(ref)
        cand_toks = tokenize(cand)
        if not cand_toks or not ref_toks:
            scores.append(0.0)
            continue
        lcs = lcs_length(ref_toks, cand_toks)
        prec = lcs / max(1, len(cand_toks))
        rec = lcs / max(1, len(ref_toks))
        if prec == 0 and rec == 0:
            scores.append(0.0)
            continue
        num = (1 + beta * beta) * prec * rec
        den = rec + beta * beta * prec + 1e-9
        scores.append(num / den)
    return float(sum(scores) / max(1, len(scores)))


def build_idf(refs: List[str], max_n: int = 4) -> Dict[Tuple[str, ...], float]:
    """
    Build n-gram IDF values from the reference corpus.
    """
    N = len(refs)
    df: Counter = Counter()
    for ref in refs:
        toks = tokenize(ref)
        ngram_set = set()
        for n in range(1, max_n + 1):
            ngram_set.update(ngrams(toks, n))
        df.update(ngram_set)
    idf = {}
    for ng, d in df.items():
        idf[ng] = math.log((N + 1) / (d + 1)) + 1.0  # Add-1 smoothing
    return idf


def cider_score(references: List[str], candidates: List[str], max_n: int = 4) -> float:
    """
    Simplified CIDEr: average TF-IDF cosine similarity and multiply by 10 to match the paper scale.
    """
    idf = build_idf(references, max_n=max_n)

    def tfidf_vec(text: str) -> Dict[Tuple[str, ...], float]:
        toks = tokenize(text)
        vec: Dict[Tuple[str, ...], float] = defaultdict(float)
        for n in range(1, max_n + 1):
            counts = Counter(ngrams(toks, n))
            total_ngrams = sum(counts.values())
            if total_ngrams == 0:
                continue
            for ng, cnt in counts.items():
                # TF: term frequency (count / total ngrams for this n)
                # IDF: inverse document frequency
                tf = cnt / total_ngrams
                vec[ng] += tf * idf.get(ng, 0.0)
        return vec

    def cosine(a: Dict[Tuple[str, ...], float], b: Dict[Tuple[str, ...], float]) -> float:
        if not a or not b:
            return 0.0
        common = set(a.keys()) & set(b.keys())
        num = sum(a[k] * b[k] for k in common)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        if na == 0 or nb == 0:
            return 0.0
        return num / (na * nb)

    scores: List[float] = []
    for ref, cand in zip(references, candidates):
        vr = tfidf_vec(ref)
        vc = tfidf_vec(cand)
        scores.append(cosine(vr, vc) * 10.0)
    return float(sum(scores) / max(1, len(scores)))

# -----------------------------------------------------------------
# Multi-GPU worker function
# -----------------------------------------------------------------
def streaming_worker(
    device_id: int,
    model_path: str,
    model_base: str,
    rows: List[Dict],
    video_root: str,
    prompt: str,
    window_size: int,
    chunk_duration: int,
    text_round: int,
    previous_text: str,
    pos_mode: str,
    all_text: bool,
    recompute: bool,
    text_sink: Optional[int],
    text_sliding_window: Optional[int],
    temperature: float,
    repetition_penalty: float,
    num_workers: int,
    print_interval: int,
    start_idx: int,
    repetition_penalty_scope: str = "turn",
):
    """StreamingVLM worker function that handles data on the selected GPU"""
    # Set the device
    torch.cuda.set_device(device_id)
    device = f"cuda:{device_id}"
    
    # Load the model（each worker loads on its own GPU）
    model, processor = load_model_and_processor(model_path, model_base, device_id=device_id)
    
    # Assign samples to this device
    idxs = list(range(len(rows)))
    idxs_on_device = idxs[device_id::num_workers]
    
    references: List[str] = []
    candidates: List[str] = []
    results: List[Dict] = []
    num_skipped = 0
    total_samples = len(rows)
    
    for local_idx, idx in enumerate(idxs_on_device):
        r = rows[idx]
        video_path = build_video_path(video_root, r["league"], r["season"], r["match"], r["half"])
        if not os.path.exists(video_path):
            num_skipped += 1
            continue
        
        # Compute the time range
        start_time = r["start"]
        end_time = r["end"]
        duration = end_time - start_time
        
        if duration <= 0:
            num_skipped += 1
            continue
        
        # For batch evaluation, process the specific time range [start, end)
        actual_duration = min(duration, TOTAL_VIDEO_DURATION)
        
        # Call the inference function
        pred_responses = streaming_inference(
            model_path=model_path,
            video_path=video_path,
            output_dir=None,
            model_base=model_base,
            model=model,
            processor=processor,
            window_size=window_size,
            chunk_duration=chunk_duration,
            text_round=text_round,
            previous_text=previous_text,
            pos_mode=pos_mode,
            all_text=all_text,
            skip_first_chunk=0,
            recompute=recompute,
            text_sink=text_sink,
            text_sliding_window=text_sliding_window,
            temperature=temperature,
            duration=actual_duration,
            query=prompt,
            repetition_penalty=repetition_penalty,
            repetition_penalty_scope=repetition_penalty_scope,
            quiet=True,
            emit_json=False,
            time_test=False,
            video_start_offset=start_time,
        )
        
        # Merge all responses as the prediction
        if pred_responses:
            responses = [resp.get('response', '').strip() for resp in pred_responses if resp.get('response', '').strip()]
            if responses:
                pred_text = " ".join(responses).strip()
                if pred_text and not pred_text[-1] in '.!?':
                    pred_text += "."
            else:
                pred_text = ""
        else:
            pred_text = ""
        
        references.append(r["gt"])
        candidates.append(pred_text)
        
        results.append({
            "league": r["league"],
            "season": r["season"],
            "match": r["match"],
            "half": r["half"],
            "start": r["start"],
            "end": r["end"],
            "gt": r["gt"],
            "pred": pred_text,
            "video_path": video_path,
        })
        
        # Print ground truth and prediction every fixed number of samples, including the first sample
        if print_interval > 0 and ((local_idx + 1) % print_interval == 0 or local_idx == 0):
            print(f"\n{'='*80}")
            print(f"[GPU {device_id}] [sample {start_idx + idx + 1}/{total_samples}] {r['league']}/{r['season']}/{r['match']} {r['half']} [{start_time:.1f}s-{end_time:.1f}s]")
            print(f"{'='*80}")
            print(f"GT:   {r['gt']}")
            print(f"Pred: {pred_text}")
            print(f"{'='*80}\n")
    
    return {
        "references": references,
        "candidates": candidates,
        "results": results,
        "num_skipped": num_skipped,
    }

# -----------------------------------------------------------------
# Main logic
# -----------------------------------------------------------------
if __name__ == "__main__":
    default_video = "Baidu_NBA_EN/NBA.2015.06.09.Warriors.vs.Cavaliers.720p.HDTV.60fps.x264.mp4"

    args = argparse.ArgumentParser()
    args.add_argument("--pos_mode", type=str, default="shrink", choices=["append", "shrink"])
    args.add_argument("--all_text", action="store_true", default=False)
    args.add_argument("--model_path", type=str, default="mit-han-lab/StreamingVLM")
    args.add_argument("--model_base", type=str, choices=["Qwen2_5", "Qwen2", "VILA"], default="Qwen2_5")
    args.add_argument("--video_path", type=str, default=default_video)
    args.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    args.add_argument("--chunk_duration", type=int, default=DEFAULT_CHUNK_DURATION)
    args.add_argument("--text_round", type=int, default=DEFAULT_TEXT_ROUND)
    args.add_argument("--previous_text", type=str, default="THis is a video with title 'Golden State Warriors’ BEST PLAYS from the 2024-25 NBA Season'. This is Highlight of Warriors. Curry is going to score a 3-pointer")
    args.add_argument("--skip_first_chunk", type=int, default=0)
    args.add_argument("--recompute", action='store_true')
    args.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    args.add_argument("--repetition_penalty", type=float, default=DEFAULT_REPETITION_PENALTY)
    args.add_argument("--repetition_penalty_scope", choices=("turn", "prompt"), default="turn")
    # Both None: no truncation
    # One None and the other not: treat None as 0 (keep nothing), so both are applied
    # Both non-None: apply both
    args.add_argument("--text_sink", type=int, default=DEFAULT_TEXT_SINK)
    args.add_argument("--text_sliding_window", type=int, default=DEFAULT_TEXT_SLIDING_WINDOW)

    args.add_argument("--output_dir", type=str)
    args.add_argument("--emit_json", action="store_true", help="Emit per-second JSON lines to stdout")

    args.add_argument("--test_data_json", type=str, default=None)
    args.add_argument("--test_data_idx", type=int, default=None)

    args.add_argument("--gt_json", type=str, default=None)
    args.add_argument("--gt_idx", type=int, default=0)
    
    # Upstream implementation note.
    args.add_argument("--goal_json", type=str, default="eval/GOAL/caption/goal.json", help="Path to goal.json; enables batch evaluation when provided")
    args.add_argument("--video_root", type=str, default="/path/to/SoccerNet/videos", help="Video root directory")
    args.add_argument("--prompt_file", type=str, default="eval/GOAL/caption/prompt.txt", help="Prompt file path")
    args.add_argument("--max_samples", type=int, default=0, help="Optional: evaluate only the first N samples; 0 means all")
    args.add_argument("--eval_output", type=str, default=None, help="Optional: JSONL path for saved predictions")
    args.add_argument("--print_interval", type=int, default=10, help="Print ground truth and predictions every N samples")
    args.add_argument("--num_workers", type=int, default=8, help="Number of GPUs to use; 0 means single GPU, >0 means multi-GPU parallelism")

    
    args = args.parse_args()

    # Run batch evaluation when goal_json is provided
    if args.goal_json is not None:
        # Batch evaluation mode
        data = load_goal_json(args.goal_json)
        prompt = load_prompt(args.prompt_file) if args.prompt_file else "Commentate on this match"
        rows = flatten_samples(data)
        if args.max_samples and args.max_samples > 0:
            rows = rows[: args.max_samples]
        
        # Determine the number of GPUs to use
        if args.num_workers > 0:
            num_workers = min(args.num_workers, torch.cuda.device_count())
        else:
            num_workers = 1
        
        if num_workers == 0:
            print("No GPU detected; using CPU mode")
            num_workers = 1
            use_multiprocessing = False
        else:
            use_multiprocessing = num_workers > 1
            if use_multiprocessing:
                print(f"Using {num_workers} GPUs for parallel inference")
            else:
                print("Using single-GPU mode")
        
        t0 = time.time()
        total_samples = len(rows)
        
        if use_multiprocessing:
            # Multi-GPU parallel processing
            multiprocessing.set_start_method('spawn', force=True)
            
            # Create the worker function
            worker_fn = partial(
                streaming_worker,
                model_path=args.model_path,
                model_base=args.model_base,
                rows=rows,
                video_root=args.video_root,
                prompt=prompt,
                window_size=args.window_size,
                chunk_duration=args.chunk_duration,
                text_round=args.text_round,
                previous_text=args.previous_text,
                pos_mode=args.pos_mode,
                all_text=args.all_text,
                recompute=args.recompute,
                text_sink=args.text_sink,
                text_sliding_window=args.text_sliding_window,
                temperature=args.temperature,
                repetition_penalty=args.repetition_penalty,
                repetition_penalty_scope=args.repetition_penalty_scope,
                num_workers=num_workers,
                print_interval=args.print_interval,
                start_idx=0,
            )
            
            # Use multiprocessing
            worker_results = local_mp(
                list(range(num_workers)),
                worker_fn,
                desc="streaming_inference",
                num_workers=num_workers
            )
            
            # Merge all worker results
            all_references: List[str] = []
            all_candidates: List[str] = []
            all_results: List[Dict] = []
            total_skipped = 0
            
            for result in worker_results:
                all_references.extend(result["references"])
                all_candidates.extend(result["candidates"])
                all_results.extend(result["results"])
                total_skipped += result["num_skipped"]
            
            references = all_references
            candidates = all_candidates
            results = all_results
            num_skipped = total_skipped
        else:
            # Single-GPU or CPU mode
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            model, processor = load_model_and_processor(args.model_path, args.model_base)
            
            references: List[str] = []
            candidates: List[str] = []
            results: List[Dict] = []
            num_skipped = 0
            
            for idx, r in enumerate(rows):
                video_path = build_video_path(args.video_root, r["league"], r["season"], r["match"], r["half"])
                if not os.path.exists(video_path):
                    num_skipped += 1
                    print(f"[{idx+1}/{total_samples}] Skipping: video file does not exist {video_path}")
                    continue
                
                # Compute the time range
                start_time = r["start"]
                end_time = r["end"]
                duration = end_time - start_time
                
                if duration <= 0:
                    num_skipped += 1
                    print(f"[{idx+1}/{total_samples}] Skipping: invalid time range {start_time}-{end_time}")
                    continue
                
                # For batch evaluation, process the specific time range [start, end)
                # Upstream implementation note.
                actual_duration = min(duration, TOTAL_VIDEO_DURATION)
                
                print(f"[{idx+1}/{total_samples}] Processing: {r['league']}/{r['season']}/{r['match']} {r['half']} [{start_time:.1f}s-{end_time:.1f}s]")
                
                # Upstream implementation note.
                pred_responses = streaming_inference(
                    model_path=args.model_path,
                    video_path=video_path,
                    output_dir=None,  # Do not save per-video outputs during batch evaluation
                    model_base=args.model_base,
                    model=model,
                    processor=processor,
                    window_size=args.window_size,
                    chunk_duration=args.chunk_duration,
                    text_round=args.text_round,
                    previous_text=args.previous_text,
                    pos_mode=args.pos_mode,
                    all_text=args.all_text,
                    skip_first_chunk=0,  # Start from the beginning of the time range
                    recompute=args.recompute,
                    text_sink=args.text_sink,
                    text_sliding_window=args.text_sliding_window,
                    temperature=args.temperature,
                    duration=actual_duration,
                    query=prompt,
                    repetition_penalty=args.repetition_penalty,
                    repetition_penalty_scope=args.repetition_penalty_scope,
                    quiet=True,
                    emit_json=False,
                    time_test=False,
                    video_start_offset=start_time,  # Start reading the video from the specified time
                )
                
                # Merge all responses as the prediction
                # For the full [start, end) range, merge all chunk responses into one complete commentary
                # Each sample corresponds to one time range and one complete commentary, so multiple chunk responses must be merged
                if pred_responses:
                    # Collect all non-empty responses; streaming_inference has already stripped response[:-4] and removed " ..."
                    responses = [resp.get('response', '').strip() for resp in pred_responses if resp.get('response', '').strip()]
                    if responses:
                        # Merge all responses into one complete commentary
                        # Join chunk responses with spaces to form one complete commentary sentence
                        pred_text = " ".join(responses).strip()
                        # Upstream implementation note.
                        if pred_text and not pred_text[-1] in '.!?':
                            pred_text += "."
                    else:
                        pred_text = ""
                else:
                    pred_text = ""
                
                references.append(r["gt"])
                candidates.append(pred_text)
                
                results.append({
                    "league": r["league"],
                    "season": r["season"],
                    "match": r["match"],
                    "half": r["half"],
                    "start": r["start"],
                    "end": r["end"],
                    "gt": r["gt"],
                    "pred": pred_text,
                    "video_path": video_path,
                })
                
                # Print ground truth and prediction every fixed number of samples, including the first sample
                if args.print_interval > 0 and ((idx + 1) % args.print_interval == 0 or idx == 0):
                    print(f"\n{'='*80}")
                    print(f"[sample {idx + 1}/{total_samples}] {r['league']}/{r['season']}/{r['match']} {r['half']} [{start_time:.1f}s-{end_time:.1f}s]")
                    print(f"{'='*80}")
                    print(f"GT:   {r['gt']}")
                    print(f"Pred: {pred_text}")
                    print(f"{'='*80}\n")
                
                # Show progress
                if (idx + 1) % 10 == 0:
                    print(f"Processed {idx + 1}/{total_samples} samples (skipped {num_skipped})")
        
        # Save results
        if args.eval_output:
            with open(args.eval_output, "w", encoding="utf-8") as f:
                for res in results:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
            print(f"Predictions saved to: {args.eval_output}")
        
        # Filter empty predictions for more robust evaluation
        paired = [(ref, cand) for ref, cand in zip(references, candidates) if cand]
        if not paired:
            print("No valid predictions; metrics cannot be computed.")
        else:
            refs, cands = zip(*paired)
            refs = list(refs)
            cands = list(cands)
            
            # Compute metrics
            bleu = bleu_score(refs, cands)
            meteor = meteor_score(refs, cands)
            rouge_l = rouge_l_score(refs, cands)
            cider = cider_score(refs, cands)
            
            print("\n" + "="*50)
            print("Evaluation complete:")
            print(f"- BLEU:   {bleu:.4f}")
            print(f"- METEOR: {meteor:.4f}")
            print(f"- ROUGE-L:{rouge_l:.4f}")
            print(f"- CIDEr:  {cider:.4f}")
            print(f"Elapsed: {time.time() - t0:.2f}s, samples: {len(paired)}, skipped: {num_skipped}")
            print("="*50)
    else:
        # Single-video inference mode using the original logic
        if args.output_dir is None:
            os.makedirs("output", exist_ok=True)
            args.output_dir = f"output/{args.model_path.replace('/','_')}_viswin{args.window_size}_txtwin{args.text_round}_prvsink{args.text_sink}_prvwin{args.text_sliding_window}_tprt{args.temperature}.json"
        streaming_inference(**args.__dict__)
