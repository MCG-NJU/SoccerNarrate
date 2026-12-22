import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from qwen_vl_utils import vision_process as vp
from streaming_vlm.data import dpo_video_reader as reader


class SharedIndexTest(unittest.TestCase):
    def test_exact_native_sampling_and_one_bound_decoder(self):
        opened = []

        class FakeDecoder:
            metadata = SimpleNamespace(average_fps=25., num_frames=251)

            def __init__(self,path,num_ffmpeg_threads):
                opened.append((path,num_ffmpeg_threads))

            def get_frames_at(self,indices):
                return SimpleNamespace(data=torch.tensor(indices))

        reader._decoder.cache_clear()
        with patch.dict(sys.modules,{"torchcodec.decoders":SimpleNamespace(VideoDecoder=FakeDecoder)}), \
             patch.dict(os.environ,{"TORCHCODEC_NUM_THREADS":"3"}):
            windows = [dict(video="game.mkv",video_start=a,video_end=b,fps=2.,min_frames=2,max_frames=4)
                       for a,b in [(0,1),(3.1,4.1),(8.5,10.05),(1,2)]]
            old = [vp._read_video_torchcodec(w) for w in windows]
            self.assertEqual(opened,[("game.mkv",3)]*4)
            new = [reader.read_window(w) for w in windows]
            self.assertEqual(opened,[("game.mkv",3)]*5)
            for native, cached in zip(old, new):
                self.assertTrue(torch.equal(native[0], cached[0]))
                self.assertEqual(native[1:], cached[1:])
            reader.read_window(dict(windows[0],video="other.mkv"))
            self.assertEqual(reader._decoder.cache_info().currsize,1)
            with patch.object(reader.os,"getpid",return_value=-1):
                reader.read_window(dict(windows[0],video="other.mkv"))
            self.assertEqual(opened[-2:],[("other.mkv",3)]*2)
        reader._decoder.cache_clear()


if __name__ == "__main__":
    unittest.main()
