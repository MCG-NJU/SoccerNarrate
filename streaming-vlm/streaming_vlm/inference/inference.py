#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Full-match real-time streaming commentary + WebVTT subtitle generation.

Example:
    python streaming-vlm/streaming_vlm/inference/inference.py \
        --model_path JiaZihan1/SoccerNarrate-7B \
        --video_path /path/to/full_match_video.mkv \
        --output_dir output/full_match.vtt
"""
import sys
from pathlib import Path

_THIS_FILE = Path(__file__).resolve()
for _p in (_THIS_FILE.parents[2], _THIS_FILE.parents[1]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import argparse
import math
import os
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2VLForConditionalGeneration, AutoProcessor
from streaming_vlm.inference.session import StreamingSession
from streaming_vlm.utils.get_qwen_range import set_token_id_map
from qwen_vl_utils.vision_process import (
    VIDEO_TOTAL_PIXELS, VIDEO_MIN_PIXELS, VIDEO_MAX_PIXELS, FRAME_FACTOR, FPS
)
import json
from streaming_vlm.inference.qwen2_5.patch_model import convert_qwen2_5_to_streaming
from transformers import set_seed
set_seed(42)   
from streaming_vlm.data.lmm_dataset import LMMDataset
from streaming_vlm.livecc_utils import get_smart_resized_video_reader
from streaming_vlm.livecc_utils.video_process_patch import _read_video_decord_plus, _spatial_resize_video
import time
from streaming_vlm.utils.vtt_utils import open_vtt, sec2ts
# -----------------------------------------------------------------
# Global configuration
# -----------------------------------------------------------------
TOTAL_VIDEO_DURATION = 6000  # Total video duration to process (seconds)
DEFAULT_CHUNK_DURATION = 1       # Duration of each video chunk (seconds)
DEFAULT_WINDOW_SIZE = 16
DEFAULT_TEXT_ROUND = 16
DEFAULT_TEXT_SINK = 512
DEFAULT_TEXT_SLIDING_WINDOW = 512
DEFAULT_TEMPERATURE = 0.9
DEFAULT_REPETITION_PENALTY = 1.05

NFRAMES = FPS * DEFAULT_WINDOW_SIZE
MAX_PIXELS = max(min(VIDEO_MAX_PIXELS, VIDEO_TOTAL_PIXELS / NFRAMES * FRAME_FACTOR), int(VIDEO_MIN_PIXELS * 1.05))
MAX_TOKEN_PER_DURATION = 20

# -----------------------------------------------------------------
# Helper: KV cache pruning
# -----------------------------------------------------------------
def load_model_and_processor(model_path, model_base='Qwen2_5', device_id=None):
    device = (f'cuda:{device_id}' if device_id is not None else 'cuda') if torch.cuda.is_available() else 'cpu'
    if model_base == 'Qwen2_5':
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, dtype="auto", device_map=device,
            attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager"
        )
        model = convert_qwen2_5_to_streaming(model)
        processor = AutoProcessor.from_pretrained(model_path, use_fast=False)
    elif model_base == 'Qwen2':
        from streaming_vlm.inference.qwen2.patch_model import convert_qwen2_to_streaming
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path, dtype="auto", device_map=device,
            attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager"
        )
        model = convert_qwen2_to_streaming(model)
        processor = AutoProcessor.from_pretrained(model_path, use_fast=False)
    return model, processor

def printq(*args, quiet=False, **kwargs): 
    """Use like print; when quiet=True, suppress output.""" 
    if not quiet: 
        print(*args, **kwargs)
# -----------------------------------------------------------------
# Main logic
# -----------------------------------------------------------------
def streaming_inference(model_path="", 
                        video_path="", output_dir=None, 
                        model_base = 'Qwen2_5',
                        model = None,
                        processor = None,
                        window_size = DEFAULT_WINDOW_SIZE, 
                        chunk_duration = DEFAULT_CHUNK_DURATION, 
                        text_round = DEFAULT_TEXT_ROUND, 
                        previous_text = "", 
                        test_data_json = None, 
                        test_data_idx = None, 
                        pos_mode = "shrink", 
                        all_text = False, # All PEs are 1D to adapt to livecc's buggy training code
                        skip_first_chunk = 0,
                        recompute = False,
                        gt_json = None,
                        gt_idx = None,
                        text_sink = None,
                        text_sliding_window = None,
                        temperature = DEFAULT_TEMPERATURE,
                        duration = TOTAL_VIDEO_DURATION,
                        query = "Commentate on this match",
                        repetition_penalty=DEFAULT_REPETITION_PENALTY,
                        quiet=False,
                        emit_json=False,
                        time_test = False,
                        do_sample=True, repetition_penalty_scope="turn", video_start_offset=0.0,
                        ): 
    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    if chunk_duration <= 0 or window_size < chunk_duration or window_size % chunk_duration:
        raise ValueError("window_size must be a positive multiple of chunk_duration")
    if model is None or processor is None:
        model, processor = load_model_and_processor(model_path, model_base)
    elif model_base == 'Qwen2_5':
        model = convert_qwen2_5_to_streaming(model)
    else:
        from streaming_vlm.inference.qwen2.patch_model import convert_qwen2_to_streaming
        model = convert_qwen2_to_streaming(model)
    model.eval()
    set_token_id_map(processor.tokenizer)

    # Load GT
    use_gt = False
    if gt_json is not None:
        use_gt = True
        with open(gt_json, 'r') as f:
            for i,line in enumerate(f):
                if i == gt_idx:
                    gt_dict = json.loads(line)
                    break
            else:
                raise IndexError(f"Missing GT row {gt_idx}")

    # Load from dataset #########################################################
    from_dataset = False
    if test_data_json is not None:
        assert test_data_idx is not None
        dataset = LMMDataset(
            train_annotation_paths=[
               test_data_json
            ], 
            processor=processor, # Pass in the initialized processor
            with_context=False, # Do not use context
            return_conversation=True,
        ).getitem(test_data_idx)
        from_dataset = True

    if not from_dataset:

        # Try different path combinations to find the video
        video_reader = None
        if os.path.exists(video_path):
            video_reader, resized_height, resized_width = get_smart_resized_video_reader(video_path, MAX_PIXELS)
        elif os.path.exists(os.path.join(os.getenv('DATASET_PATH', ""), video_path)):
            video_path = os.path.join(os.environ['DATASET_PATH'], video_path)
            video_reader, resized_height, resized_width = get_smart_resized_video_reader(video_path, MAX_PIXELS)
        elif os.path.exists(os.path.join(os.getenv('EVAL_DATASET_PATH', ""), video_path)):
            video_path = os.path.join(os.environ['EVAL_DATASET_PATH'], video_path)
            video_reader, resized_height, resized_width = get_smart_resized_video_reader(video_path, MAX_PIXELS)
        elif os.getenv('UPLOAD_DATASET_PATH') and os.path.exists(os.path.join(os.getenv('UPLOAD_DATASET_PATH', ""), video_path)):
            # Handle uploaded videos with UPLOAD_DATASET_PATH
            video_path = os.path.join(os.environ['UPLOAD_DATASET_PATH'], video_path)
            video_reader, resized_height, resized_width = get_smart_resized_video_reader(video_path, MAX_PIXELS)
        else:
            # If none of the above paths work, raise an error with debug info
            raise FileNotFoundError(
                f"Video file not found. Tried the following paths:\n"
                f"  1. {video_path} (exists: {os.path.exists(video_path)})\n"
                f"  2. {os.path.join(os.getenv('DATASET_PATH', ''), video_path)} (exists: {os.path.exists(os.path.join(os.getenv('DATASET_PATH', ''), video_path))})\n"
                f"  3. {os.path.join(os.getenv('EVAL_DATASET_PATH', ''), video_path)} (exists: {os.path.exists(os.path.join(os.getenv('EVAL_DATASET_PATH', ''), video_path))})\n"
                f"  4. {os.path.join(os.getenv('UPLOAD_DATASET_PATH', ''), video_path) if os.getenv('UPLOAD_DATASET_PATH') else 'UPLOAD_DATASET_PATH not set'}"
            )

        video_reader.get_frame_timestamp(0) # array([0.0, 0.01668333], dtype=float32)
        if duration is None or duration <= 0:
            try:
                last_ts = video_reader.get_frame_timestamp(len(video_reader) - 1)
                video_end_s = float(last_ts[1]) if len(last_ts) >= 2 else float(last_ts[0])
                duration = max(0.0, video_end_s - video_start_offset - skip_first_chunk * chunk_duration)
            except Exception:
                duration = TOTAL_VIDEO_DURATION
        # video_pts = torch.from_numpy(video_reader._frame_pts[:, 1]) # End timestamp for each frame
        printq(f"resized_height: {resized_height}, resized_width: {resized_width}", quiet=quiet)
    elif duration is None:
        duration = TOTAL_VIDEO_DURATION
    ##############################################################################
    # Prepare subtitle file header ##############################################
    if output_dir is not None:
        if os.path.exists(output_dir):
            os.remove(output_dir)
        with open_vtt(output_dir):  # Write WEBVTT header
            pass
        printq(f"Subtitles will be written to: {output_dir}", quiet=quiet)
    ##############################################################################

    if from_dataset:
        conversation = dataset['conversation']
        if conversation[0]['role'] == 'previous text':
            previous_text = conversation[0]['content']
            conversation = conversation[1:]
        duration = min(duration, len(conversation) // 2 * chunk_duration)
    session = StreamingSession(model, processor, previous=previous_text, text_round=text_round,
                               visual_round=window_size // chunk_duration, text_sink=text_sink,
                               text_window=text_sliding_window, pos_mode=pos_mode, all_text=all_text,
                               recompute=recompute)
    generation = dict(max_new_tokens=MAX_TOKEN_PER_DURATION, do_sample=do_sample,
                      pad_token_id=processor.tokenizer.eos_token_id, repetition_penalty=repetition_penalty,
                      repetition_penalty_scope=repetition_penalty_scope)
    if do_sample:
        generation['temperature'] = temperature
    num_chunks = math.ceil(duration / chunk_duration)

    responses = []
    printq(f"num_chunks: {num_chunks}", quiet=quiet)
    if time_test:
        time_results = []
    for i in range(num_chunks):
        _sync()
        loop_start = time.perf_counter()
        section_time = {k: 0.0 for k in ['PKV', 'CHECK', 'VIDEO', 'INPUT', 'GEN', 'POST']}
    
        start_time = video_start_offset + (i + skip_first_chunk) * chunk_duration

        _t = time.perf_counter()
        if from_dataset:
            current_video_chunk = conversation[2*i]['content'][1]['video']
            start_time += dataset['start_timestamp']
        else:
            stop_time = min(start_time + chunk_duration, video_start_offset + skip_first_chunk * chunk_duration + duration)
            ele = {'type': 'video', 'video': video_path, 'video_start': start_time, 'video_end': stop_time}
            try:
                current_video_chunk, _, _ = _read_video_decord_plus(
                    ele, return_pts=True, strict_fps=True, only_get_last_frame=int(chunk_duration*FPS), vr=video_reader)
            except ValueError as exc:
                if 'Empty video segment' not in str(exc):
                    raise
                break  # caller requested a duration beyond EOF
            current_video_chunk = _spatial_resize_video(current_video_chunk)
        section_time['VIDEO'] = time.perf_counter() - _t
        if from_dataset:
            stop_time = start_time + chunk_duration
        time_key = f'Time={start_time:.1f}-{stop_time:.1f}s'
        user = {'role': 'user', 'content': [{'type': 'text', 'text': time_key}, {'type': 'video'}]}
        if i == 0:
            user['content'].append({'type': 'text', 'text': query})
        response, spoken = session.step(i, user, current_video_chunk, generation,
                                       teacher_text=gt_dict[time_key]['phrase'] if use_gt else None,
                                       timings=section_time if time_test or not quiet else None)
        section_time["decoded_tokens"] = session.decoded_tokens
        _t = time.perf_counter()
        segment = {'response': spoken, 'start_time': start_time, 'end_time': stop_time}
        responses.append(segment)
        printq(f"{time_key}: {response} [KV={session.cache.get_seq_length()}]", flush=True, quiet=quiet)
        if emit_json:
            print(json.dumps({'type': 'segment', 'start': start_time, 'end': stop_time,
                              'text': spoken}, ensure_ascii=False), flush=True)
        _sync();section_time['POST'] += (time.perf_counter() - _t)

        # ------------------------- Print profiling results -----------------
        _sync()
        loop_total = time.perf_counter() - loop_start
        printq(
            f"[Loop {i}] total={loop_total:.3f}s | "
            f"PKV={section_time['PKV']:.3f}s | "
            f"CHECK={section_time['CHECK']:.3f}s | "
            f"VIDEO={section_time['VIDEO']:.3f}s | "
            f"INPUT={section_time['INPUT']:.3f}s | "
            f"GEN={section_time['GEN']:.3f}s | "
            f"POST={section_time['POST']:.3f}s",
            flush=True,
            quiet=quiet,
        )
        if time_test:
            time_results.append(section_time)
        # ============================================================

        # ★ Write WebVTT
        ts_start = sec2ts(start_time)
        ts_end = sec2ts(stop_time)
        if output_dir is not None:
            with open_vtt(output_dir) as vf:
                vf.write(f"{ts_start} --> {ts_end}\n Infer Time: {loop_total:.3f}s\n {spoken}\n\n")
    if output_dir is not None:
        printq(f"\n✅ Subtitles saved to: {output_dir}\n", quiet=quiet)
    if time_test:
        return time_results
    return responses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Single-video streaming commentary inference for SoccerNarrate."
    )
    parser.add_argument("--model_path", type=str, default="mit-han-lab/StreamingVLM")
    parser.add_argument("--model_base", type=str, choices=["Qwen2_5", "Qwen2"], default="Qwen2_5")
    parser.add_argument("--video_path", type=str, required=True, help="Path to input video (.mp4 / .mkv)")
    parser.add_argument("--output_dir", type=str, default=None, help="Output WebVTT file path (e.g., output/Goal.vtt)")
    parser.add_argument("--query", type=str, default="Commentate on this match.")
    parser.add_argument("--previous_text", type=str, default="")
    parser.add_argument("--duration", type=float, default=None, help="Max duration in seconds (default: full video)")
    parser.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--chunk_duration", type=int, default=DEFAULT_CHUNK_DURATION)
    parser.add_argument("--text_round", type=int, default=DEFAULT_TEXT_ROUND)
    parser.add_argument("--text_sink", type=int, default=DEFAULT_TEXT_SINK)
    parser.add_argument("--text_sliding_window", type=int, default=DEFAULT_TEXT_SLIDING_WINDOW)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--repetition_penalty", type=float, default=DEFAULT_REPETITION_PENALTY)
    parser.add_argument("--pos_mode", type=str, default="shrink", choices=["append", "shrink"])
    parser.add_argument("--all_text", action="store_true", default=False)
    parser.add_argument("--skip_first_chunk", type=int, default=0)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--greedy", dest="do_sample", action="store_false")
    parser.add_argument("--repetition_penalty_scope", choices=("turn", "prompt"), default="turn")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--emit_json", action="store_true", help="Emit per-second JSON lines to stdout")
    parser.add_argument("--test_data_json", type=str, default=None)
    parser.add_argument("--test_data_idx", type=int, default=None)
    parser.add_argument("--gt_json", type=str, default=None)
    parser.add_argument("--gt_idx", type=int, default=0)

    args = parser.parse_args()

    if args.output_dir is None:
        os.makedirs("output", exist_ok=True)
        stem = Path(args.video_path).stem
        args.output_dir = f"output/{stem}.vtt"
    else:
        Path(args.output_dir).parent.mkdir(parents=True, exist_ok=True)

    streaming_inference(**vars(args))
