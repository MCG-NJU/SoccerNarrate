"""Opt-in TorchCodec reader: reuse the last movie's frame index in each loader process."""
from functools import lru_cache
import inspect
import os

import torch
from qwen_vl_utils import vision_process

BACKEND = "cached_torchcodec"
_WITH_METADATA = "return_video_metadata" in inspect.signature(vision_process.fetch_video).parameters


@lru_cache(maxsize=1)
def _decoder(pid, path, threads):
    # pid is part of the key so forked loader workers never reuse a parent's native decoder.
    from torchcodec.decoders import VideoDecoder
    return VideoDecoder(path, num_ffmpeg_threads=threads)


def read_window(ele):
    decoder = _decoder(os.getpid(), ele["video"], int(os.environ.get("TORCHCODEC_NUM_THREADS", 8)))
    fps = decoder.metadata.average_fps
    first, last, span = vision_process.calculate_video_frame_range(ele, decoder.metadata.num_frames, fps)
    count = vision_process.smart_nframes(ele, total_frames=span, video_fps=fps)
    # Identical indices, exact seeking and sample FPS to Qwen's native TorchCodec reader.
    indices = torch.linspace(first, last, count).round().long().tolist()
    frames = decoder.get_frames_at(indices=indices).data
    sample_fps = count / max(span, 1e-6) * fps
    if _WITH_METADATA:
        metadata = dict(fps=fps, frames_indices=indices, total_num_frames=span, video_backend="torchcodec")
        return frames, metadata, sample_fps
    return frames, sample_fps


def register_if_requested():
    if os.environ.get("FORCE_QWENVL_VIDEO_READER") == BACKEND:
        # A distinct backend name leaves the native reader, resizing, fallback,
        # model preprocessing, and other DPO/SFT entrypoints unchanged.
        vision_process.VIDEO_READER_BACKENDS[BACKEND] = read_window
