"""Causally exact KV lifecycle for one live video and its independent text/video windows."""
import time
import torch

from .generate.streaming_cache import StreamingCache
from .history import History, strip_pause
from .streaming_args import StreamingArgs


def _stack(videos, key):
    values = [v[key] for v in videos if v.get(key) is not None]
    return torch.cat(values) if values else None


class StreamingSession:
    def __init__(self, model, processor, *, previous, text_round, visual_round, text_sink,
                 text_window, pos_mode, all_text, recompute):
        self.model, self.processor, self.tok = model, processor, processor.tokenizer
        self.history = History(processor, model.device, previous, text_round, visual_round, text_sink, text_window)
        self.args = StreamingArgs(pos_mode, all_text)
        self.recompute = recompute
        self.cache = StreamingCache()
        self.end = self.tok.encode("<|im_end|>\n", add_special_tokens=False, return_tensors="pt").to(model.device)
        self.eos = model.generation_config.eos_token_id
        self.eos = {self.eos} if isinstance(self.eos, int) else set(self.eos or [])

    def _positions(self, ids, videos):
        self.args.input_ids = ids
        self.args.video_grid_thw = _stack(videos, "video_grid_thw")
        self.args.second_per_grid_ts = _stack(videos, "second_per_grid_ts")

    def _video_kwargs(self, videos):
        if not videos:
            return {}
        key = "video_embeds" if "video_embeds" in videos[0] else "pixel_values_videos"
        return {key: _stack(videos, key), "video_grid_thw": _stack(videos, "video_grid_thw"),
                "second_per_grid_ts": _stack(videos, "second_per_grid_ts")}

    def _prefill_tail(self, ids, all_videos, suffix_videos):
        """Only the untouched causal prefix is valid after an edit, even for pre-RoPE K."""
        cached = self.cache.get_seq_length()
        if cached > ids.shape[1]:
            raise RuntimeError("Cache extends beyond the retained IDs")
        if cached < ids.shape[1]:
            self._positions(ids, all_videos)
            self.model.model(input_ids=ids[:, cached:], past_key_values=self.cache, use_cache=True,
                             attention_mask=torch.ones_like(ids), streaming_args=self.args,
                             cache_position=torch.arange(cached, ids.shape[1], device=ids.device),
                             **self._video_kwargs(suffix_videos))
        if self.cache.get_seq_length() != ids.shape[1]:
            raise RuntimeError("Prefill did not synchronize the token and KV histories")

    @torch.inference_mode()
    def step(self, index, user, frames, generation, *, teacher_text=None, timings=None):
        last = time.perf_counter()
        def finish_section(name):
            nonlocal last
            if timings is not None:
                if self.model.device.type == "cuda":
                    torch.cuda.synchronize(self.model.device)
                now = time.perf_counter()
                timings[name], last = now - last, now

        retained = self.history.advance(index)
        old_videos = self.history.retained_videos()
        if retained is not None and not self.recompute:
            self.cache.crop(retained)
            if self.args.pos_mode == "append":
                # The reusable prefix is text-only; its absolute positions are unchanged.
                self.args.last_cache_position = retained - 1
            self._prefill_tail(self.history.ids, old_videos, old_videos)
        finish_section("PKV")

        text = self.processor.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
        user_idx = text.index("<|im_start|>user\n")
        chunk = self.processor(text=[text[user_idx:]], videos=frames, return_tensors="pt").to(self.model.device)
        prompt = chunk["input_ids"]
        video = {k: v for k, v in chunk.items() if k in ("pixel_values_videos", "video_grid_thw", "second_per_grid_ts")}
        if not self.recompute:
            # Towers have no cross-round state. Reuse image features, not language-layer K/V.
            features = self.model.model.get_video_features(video.pop("pixel_values_videos"), video["video_grid_thw"])
            video["video_embeds"] = torch.cat(features) if isinstance(features, (tuple, list)) else features
        videos = [*old_videos, video]
        ids = torch.cat((self.history.ids, prompt), dim=1)
        self._positions(ids, videos)
        finish_section("INPUT")
        outputs = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, return_dict_in_generate=True,
            past_key_values=None if self.recompute else self.cache, streaming_args=self.args,
            **self._video_kwargs(videos if self.recompute else [video]), **generation)
        finish_section("GEN")
        emitted = outputs.sequences[:, ids.shape[1]:]
        self.decoded_tokens = emitted.shape[1]
        tokens = emitted[:, :-1] if int(emitted[0, -1]) in self.eos else emitted
        response = self.tok.decode(tokens[0], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        self.cache = outputs.past_key_values
        if teacher_text is not None and teacher_text != response:
            self.cache.crop(ids.shape[1])
            if self.args.pos_mode == "append":
                # Restore the prompt's final text position, not the sampled answer's.
                self.args.last_cache_position -= max(0, emitted.shape[1] - 1)
            response = teacher_text
            tokens = self.tok.encode(response, add_special_tokens=False, return_tensors="pt").to(ids.device)
        answer = torch.cat((tokens, self.end), dim=1)
        spoken = strip_pause(response)
        self.history.append(index, prompt, answer, spoken, video)
        # HF returns the sampled last token *outside* its cache. A length stop
        # may additionally need synthetic EOS; LF separates successive turns.
        self._prefill_tail(self.history.ids, videos, [])
        finish_section("POST")
        return response, spoken
