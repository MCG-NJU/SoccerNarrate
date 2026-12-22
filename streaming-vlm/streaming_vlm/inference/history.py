"""Single-stream chat history. A causal cache can only reuse an unchanged prefix."""
from dataclasses import dataclass

import torch

from streaming_vlm.utils.get_qwen_range import get_qwen_range, previous_text_body
from streaming_vlm.utils.text_window_utils import compute_middle_truncation


def strip_pause(text):
    return text.removesuffix(" ...") if text.endswith(" ...") else text.removesuffix("...")


def join_turn(previous, spoken):
    if not spoken.strip():
        return previous
    separator = " " if previous and not previous[-1].isspace() and not spoken[0].isspace() else ""
    return previous + separator + spoken


def decode(tokenizer, ids):
    return tokenizer.decode(ids.flatten().tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)


@dataclass
class Round:
    index: int
    user: torch.Tensor       # includes role, EOS and separating LF
    assistant: torch.Tensor  # includes role, EOS and separating LF
    spoken: str
    vision: dict
    vision_start: int
    vision_end: int


class History:
    def __init__(self, processor, device, previous, text_round, visual_round, text_sink, text_window):
        if min(text_round, visual_round) < 1:
            raise ValueError("Text and visual windows must each contain at least one turn")
        if any(n is not None and n < 0 for n in (text_sink, text_window)):
            raise ValueError("Text token budgets must be non-negative")
        self.tok = processor.tokenizer
        self.text_round, self.visual_round = text_round, visual_round
        self.sink, self.window = text_sink, text_window
        self.previous = {"role": "previous text", "content": ""}
        empty = processor.apply_chat_template([self.previous], tokenize=False)
        ids = self.tok.encode(empty, add_special_tokens=False, return_tensors="pt").to(device)
        start, stop = previous_text_body(ids, self.tok, strict=True)
        self.header, self.closing = ids[:, :start], ids[:, stop:]
        self.header_text = decode(self.tok, self.header)
        self.user_header_len = len(self.tok.encode("<|im_start|>user\n", add_special_tokens=False))
        self.rounds = []
        self.prefix = self.set_previous(previous)
        self.ids = self.prefix

    def set_previous(self, text):
        # Retokenize the joined body: e.g. " Barcelona" is its natural BPE token,
        # not a borrowed/stale K/V for either " " or "Barcelona".
        # Include the role newline: it can share a BPE token with leading whitespace.
        ids = self.tok.encode(self.header_text + text, add_special_tokens=False, return_tensors="pt").to(self.header.device)
        if self.sink is not None or self.window is not None:
            cut = compute_middle_truncation(input_ids=ids, body_start=self.header.shape[1], body_end=ids.shape[1]-1,
                                            keep_left=self.sink, keep_right=self.window, tokenizer=self.tok)
            a, b = cut["cut_start"], cut["cut_end"]
            if a is not None:
                ids = torch.cat((ids[:, :a], ids[:, b+1:]), dim=1)
        self.previous["content"] = decode(self.tok, ids).removeprefix(self.header_text)
        return torch.cat((ids, self.closing), dim=1)

    def append(self, index, prompt, answer, spoken, vision):
        user_start, user_end = get_qwen_range(prompt, "user", 0)
        if user_start != 0:
            raise ValueError("Chunk prompts must start at the actual user role")
        user, assistant_header = prompt[:, :user_end+1], prompt[:, user_end+1:]
        vstart, vend = get_qwen_range(user, "vision", 0, contain_lf=False)
        assistant = torch.cat((assistant_header, answer), dim=1)
        self.rounds.append(Round(index, user, assistant, spoken, vision, vstart, vend))
        self.ids = torch.cat((self.ids, user, assistant), dim=1)

    def retained_videos(self):
        return [r.vision for r in self.rounds if r.vision is not None]

    def advance(self, index):
        """Return reusable prefix length after edits, or None if IDs and KV are unchanged."""
        if index < min(self.visual_round, self.text_round):
            return None
        old_prefix = self.prefix
        parts, retained = [], []
        for r in self.rounds:
            age = index - r.index
            text, video = age < self.text_round, age < self.visual_round
            if age == self.text_round:
                joined = join_turn(self.previous["content"], r.spoken)
                if joined != self.previous["content"]:
                    self.prefix = self.set_previous(joined)
            if not (text or video):
                continue
            retained.append(r)
            if not video:
                r.vision = None
                user = torch.cat((r.user[:, :r.vision_start], r.user[:, r.vision_end+1:]), dim=1)
            elif not text:
                # The time label expires with the text; keep the video and any query after it.
                user = torch.cat((r.user[:, :self.user_header_len], r.user[:, r.vision_start:]), dim=1)
            else:
                user = r.user
            parts.append(user)
            if text:
                parts.append(r.assistant)
        self.rounds = retained
        self.ids = torch.cat([self.prefix, *parts], dim=1)
        # Compare *only* text prefix IDs. Equal video placeholders from two
        # different seconds do not imply equal embeddings or causal histories.
        n = min(old_prefix.shape[1], self.prefix.shape[1])
        diff = (old_prefix[0, :n] != self.prefix[0, :n]).nonzero()
        return int(diff[0, 0]) if diff.numel() else n
