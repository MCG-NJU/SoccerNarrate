# NOTE: Some parts were borrowed from qwen_vl_utils. We modified them for better use in LiveCC.
# Feel free to contact joyachen@u.nus.edu for any problems. Thank you!

from typing import Optional
import os, torch
import numpy as np
import decord  # NOTE: import decord should be after torch, otherwise seg fault
from transformers import logging
from torchvision import transforms

os.environ['FORCE_QWENVL_VIDEO_READER'] = 'decord+'
os.environ['VIDEO_MAX_PIXELS'] = str(int(os.environ.get('VIDEO_MAX_PIXELS', 24576 * 28 * 28))) # increase this for streaming. 24576 * 28 * 28 = 19267584
import qwen_vl_utils.vision_process
VIDEO_MIN_PIXELS = int(os.environ.get('VIDEO_MIN_PIXELS', 280*280)) # follow qwen2vl paper
FPS_MAX_FRAMES = int(os.environ.get('FPS_MAX_FRAMES', 128)) # decrease this for efficiency 
VIDEO_TOTAL_PIXELS = int(os.environ.get('VIDEO_TOTAL_PIXELS', 20491200)) # decrease this for efficiency 
VIDEO_MAX_PIXELS = int(os.environ.get('VIDEO_MAX_PIXELS', 1280*720)) # decrease this for efficiency 
FRAME_FACTOR = int(os.environ.get('FRAME_FACTOR', 2)) # decrease this for efficiency 
IMAGE_FACTOR = int(os.environ.get('IMAGE_FACTOR', 28)) # decrease this for efficiency 

from qwen_vl_utils.vision_process import (
    FORCE_QWENVL_VIDEO_READER, FPS,
    smart_nframes, smart_resize
)

logger = logging.get_logger(__name__)

logger.warning(f'{__name__}: {FORCE_QWENVL_VIDEO_READER=}, {FPS_MAX_FRAMES=}, {VIDEO_MIN_PIXELS=}, {VIDEO_TOTAL_PIXELS=}')

def _get_video_pts(vr):
    """Return vr frame end timestamps (seconds) as a numpy array, caching decord timestamp computation."""
    try:
        frame_pts = vr._frame_pts
    except Exception:
        frame_pts = None
    if frame_pts is None or len(frame_pts) == 0:
        vr.get_frame_timestamp(0)
        frame_pts = vr._frame_pts
    return frame_pts[:, 1]


def _read_video_decord_plus(ele: dict, strict_fps: bool = False, drop_last: bool = True, return_pts: bool = False, only_get_last_frame: Optional[int] = None, vr = None):
    """
    Read video using decord.VideoReader; handles more cases than _read_video_decord.

    Parameters
    ----------
    ele : dict
        A dict describing the video and optional cropping info. Supported keys:
          - "video"        : Path to the video, supports local paths / "file://" / "http(s)://"
          - "video_start"  : (optional) crop start timestamp in seconds
          - "video_end"    : (optional) crop end timestamp in seconds
          - "remote_loader": (optional) callback to load remote files when not local
    strict_fps : bool
        If True, sample frames at a fixed FPS (global constant FPS); otherwise use smart_nframes for adaptive sampling.
    drop_last : bool
        When strict_fps=True and the generated frame count exceeds FPS_MAX_FRAMES, whether to truncate extra frames (True)
        or uniformly resample down to FPS_MAX_FRAMES (False).
    return_pts : bool
        Whether to additionally return the per-frame timestamps (clip_pts).

    Returns
    -------
    clip : torch.Tensor
        Shape (T, C, H, W) where T is the number of sampled frames (as a PyTorch Tensor).
    sample_fps : float
        Effective FPS after sampling = sampled frame count / original segment frame count * original video FPS.
    clip_pts : list[float]   (only if return_pts=True)
        Timestamps (seconds) of each sampled frame.
    """

    # 1) Build VideoReader
    video_path = ele["video"]
    if os.path.exists(video_path):
        if vr is None:
            vr = decord.VideoReader(video_path, num_threads=2)
    else:
        try:
            full_video_path = os.path.join(os.environ['DATASET_PATH'], video_path)
            vr = decord.VideoReader(full_video_path, num_threads=2)
        except Exception as e:
            print(f"Error: {e}")
            raise e

    # 2) Parse crop range
    video_start = ele.get('video_start', None)
    video_end   = ele.get('video_end',   None)
    if not len(vr):
        raise ValueError("Empty video segment")
    video_fps   = vr.get_avg_fps()

    clip_idxs, clip_pts = None, None
    if video_start is not None or video_end is not None:
        # NOTE: This function is called per chunk in streaming inference.
        # Avoid scanning all frames (O(total_frames)) on every call by using binary search.
        video_pts = _get_video_pts(vr)
        if video_start is not None and float(video_start) >= float(video_pts[-1]):
            raise ValueError("Empty video segment")
        video_start = float(video_pts[0]) if video_start is None else float(video_start)
        video_end = float(video_pts[-1]) if video_end is None else float(video_end)
        if video_end < video_start:
            raise ValueError("Empty video segment")
        left = int(np.searchsorted(video_pts, video_start, side="left"))
        right = int(np.searchsorted(video_pts, video_end, side="right"))
        left = max(0, min(left, len(video_pts)))
        right = max(0, min(right, len(video_pts)))
        if left >= right:
            # An interior PTS gap is not EOF. Hold the last available frame without looking ahead.
            left = max(0, left - 1)
            right = left + 1
        clip_idxs = np.arange(left, right, dtype=int)
        clip_pts = video_pts[left:right]
        total_frames = right - left
    else:
        total_frames = len(vr)

    # 3) Sampling strategy
    if total_frames == 1:
        # On long videos a float32 timestamp plus 1e-6 can round back to itself.
        # Bypass both the empty strict-FPS grid and the adaptive sampler's minimum length.
        idx = int(clip_idxs[0]) if clip_idxs is not None else 0
        count = only_get_last_frame or FRAME_FACTOR
        clip_idxs = [idx] * count
        clip_pts = [float(_get_video_pts(vr)[idx])] * count
    elif not strict_fps:
        # Add video_metadata to ele if not present, required by smart_nframes when using fps parameter
        if 'video_metadata' not in ele:
            video_duration = total_frames / video_fps if video_fps > 0 else 0
            ele['video_metadata'] = {
                'fps': video_fps,
                'duration': video_duration,
                'total_frames': total_frames
            }
        nframes = smart_nframes(ele, total_frames=total_frames, video_fps=video_fps)
        nframes_idxs = np.linspace(0, total_frames - 1, nframes).round().astype(int)
        clip_idxs = nframes_idxs if clip_idxs is None else clip_idxs[nframes_idxs]
    else:
        if clip_pts is None:
            clip_pts = _get_video_pts(vr)
            clip_idxs = np.arange(len(clip_pts))

        expected_timestamps = np.arange(clip_pts[0], clip_pts[-1] + 1e-6, 1 / FPS)
        if not len(expected_timestamps):  # repeated PTS can also collapse the entire grid
            expected_timestamps = clip_pts[:1]

        if len(expected_timestamps) > FPS_MAX_FRAMES:
            if drop_last:
                expected_timestamps = expected_timestamps[:FPS_MAX_FRAMES]
            else:
                expected_timestamps = expected_timestamps[
                    np.linspace(0, len(expected_timestamps) - 1, FPS_MAX_FRAMES).round().astype(int)
                ]

        expected_idxs_for_clip_pts = np.searchsorted(clip_pts, expected_timestamps, side="left")
        expected_idxs_for_clip_pts = np.clip(expected_idxs_for_clip_pts, 0, len(clip_pts) - 1)
        clip_pts  = clip_pts[expected_idxs_for_clip_pts].tolist()
        clip_idxs = clip_idxs[expected_idxs_for_clip_pts].tolist()

        while len(clip_idxs) % FRAME_FACTOR != 0:
            clip_idxs.append(clip_idxs[-1])
            clip_pts.append(clip_pts[-1])

    if only_get_last_frame:
        clip_idxs = clip_idxs[-only_get_last_frame:]
        clip_pts = clip_pts[-only_get_last_frame:]

    # 4) Fetch frames and convert format (THWC -> TCHW)
    clip = torch.from_numpy(vr.get_batch(clip_idxs).asnumpy()).permute(0, 3, 1, 2)

    sample_fps = len(clip_idxs) / max(total_frames, 1e-6) * video_fps

    # 5) Return
    if return_pts:
        return clip, sample_fps, clip_pts
    return clip, sample_fps



from qwen_vl_utils.vision_process import VIDEO_READER_BACKENDS
_video_reader_backend = VIDEO_READER_BACKENDS['decord+'] = _read_video_decord_plus

def _spatial_resize_video(video: torch.Tensor, nframes: int = None):
    if not nframes:
        nframes, _, height, width = video.shape
    else:
        height, width = video.shape[2:]
    max_pixels = max(min(VIDEO_MAX_PIXELS, VIDEO_TOTAL_PIXELS / nframes * FRAME_FACTOR), int(VIDEO_MIN_PIXELS * 1.05))
    resized_height, resized_width = smart_resize(
        height,
        width,
        factor=IMAGE_FACTOR,
        min_pixels=VIDEO_MIN_PIXELS,
        max_pixels=max_pixels,
    )
    video = transforms.functional.resize(
        video,
        [resized_height, resized_width],
        interpolation=transforms.InterpolationMode.BICUBIC,
        antialias=True,
    ).float()  # need float?
    return video

def get_smart_resized_video_reader(video_path: str, max_pixels: int = None):
    video_reader = decord.VideoReader(video_path)
    nframes = min(len(video_reader), FPS_MAX_FRAMES)
    height, width, _ = video_reader.next().shape

    if max_pixels is None:
        max_pixels = max(min(VIDEO_MAX_PIXELS, VIDEO_TOTAL_PIXELS / nframes * FRAME_FACTOR), int(VIDEO_MIN_PIXELS * 1.05))
    resized_height, resized_width = smart_resize(
        height,
        width,
        factor=IMAGE_FACTOR,
        min_pixels=VIDEO_MIN_PIXELS,
        max_pixels=max_pixels,
    )
    video_reader = decord.VideoReader(video_path, num_threads=2)
    return video_reader, resized_height, resized_width

def get_smart_resized_clip(
    video_reader: decord.VideoReader, 
    resized_height: int,
    resized_width: int,
    timestamps: torch.Tensor, 
    video_pts: np.ndarray, 
    video_pts_index_from: int = 0, 
):
    while len(timestamps) % FRAME_FACTOR != 0:
        timestamps = torch.cat([timestamps, timestamps[-1:] + 1 / FPS])
    clip_idxs = []
    for timestamp in timestamps:
        while video_pts_index_from < len(video_pts) and video_pts[video_pts_index_from] < timestamp:
            video_pts_index_from += 1
        if video_pts_index_from >= len(video_pts):
            break
        clip_idxs.append(video_pts_index_from)
    while len(clip_idxs) % FRAME_FACTOR != 0:
        clip_idxs = clip_idxs[:-1]
        timestamps = timestamps[:-1]
    clip = torch.from_numpy(video_reader.get_batch(clip_idxs).asnumpy()).permute(0, 3, 1 ,2)  # thwc or cthw -> tchw
    # NOTE: windows OS may put channel first
    if (clip.shape[0] == 3) and (clip.shape[1] == len(clip_idxs)):
        clip = clip.transpose(0, 1)
    clip = transforms.functional.resize(
        clip,
        [resized_height, resized_width],
        interpolation=transforms.InterpolationMode.BICUBIC,
        antialias=True,
    )
    return clip, timestamps, clip_idxs
