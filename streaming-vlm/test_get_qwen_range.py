import unittest
from types import SimpleNamespace

import torch
from streaming_vlm.utils.get_qwen_range import get_qwen_range, previous_text_body
from streaming_vlm.utils.text_window_utils import truncate_previous_text


class Tokenizer:
    """Offline Qwen role tokens; other characters round-trip without a Hub dependency."""
    special = {"<|im_start|>": 151644, "<|im_end|>": 151645, "<|vision_start|>": 151652,
               "<|vision_end|>": 151653, "<|video_pad|>": 151656, "previous": 19702,
               " text": 1467, "system": 8948, "assistant": 77091, "user": 872,
               "\n\n": 271, "\n": 198, " Barcelona": 19001}

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=self.encode(text, **kwargs))

    def encode(self, text, *, add_special_tokens=False, return_tensors=None):
        ids = []
        while text:
            for s, id_ in self.special.items():
                if text.startswith(s):
                    ids.append(id_)
                    text = text[len(s):]
                    break
            else:
                ids.append(400 + ord(text[0]))
                text = text[1:]
        return torch.tensor([ids], dtype=torch.long) if return_tensors else ids

    def decode(self, ids, **kwargs):
        mapping = {v: k for k, v in self.special.items()}
        return "".join(mapping[n] if n in mapping else chr(n-400) for n in map(int, ids))


TOK = Tokenizer()
SYSTEM = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
PREV = "<|im_start|>previous text\nlong alpha beta gamma delta<|im_end|>\n"
USER = "<|im_start|>user\nTest<|im_end|>\n"


class RangeTests(unittest.TestCase):
    def test_unclosed_role_does_not_consume_following_turn(self):
        ids = TOK.encode("<|im_start|>previous text\nunfinished" + USER)
        self.assertIsNone(previous_text_body(ids, TOK))

    def test_explicit_role_with_or_without_system(self):
        for system in (SYSTEM, ""):
            ids = TOK.encode(system + PREV + USER, return_tensors="pt")
            for lf in (True, False):
                a, b = get_qwen_range(ids, "previous text", 0, contain_lf=lf)
                self.assertEqual(TOK.decode(ids[0,a:b+1].tolist()), PREV if lf else PREV[:-1])
            a, b = previous_text_body(ids, TOK)
            self.assertEqual(TOK.decode(ids[0,a:b].tolist()), "long alpha beta gamma delta")

    def test_missing_role_never_aliases_another_message(self):
        ids = TOK.encode(SYSTEM + PREV.replace("previous text\n", "previous text notes\n") + USER)
        for i in (0,-1,-2):
            self.assertIsNone(get_qwen_range(ids,"previous text",i,strict=False))
            with self.assertRaises(IndexError):
                get_qwen_range(ids,"previous text",i)

    def test_trim_body_only(self):
        for left, right in ((1, 0), (0, 5), (1, 5), (512, 512), (0, 0)):
            ids = TOK.encode(SYSTEM + PREV + USER, return_tensors="pt")
            a, b = previous_text_body(ids, TOK)
            inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
            truncate_previous_text(inputs, TOK, left, right)
            new = inputs["input_ids"]
            aa, bb = previous_text_body(new, TOK)
            self.assertTrue(torch.equal(ids[:, :a], new[:, :aa]))
            self.assertTrue(torch.equal(ids[:, b:], new[:, bb:]))
            self.assertTrue(torch.equal(torch.ones_like(new), inputs["attention_mask"]))
            if left or right:
                self.assertLessEqual(bb-aa, left+right)
            else:
                self.assertTrue(torch.equal(ids, new))

    def test_empty_role(self):
        ids = TOK.encode(SYSTEM + PREV.replace("long alpha beta gamma delta", "") + USER)
        a, b = previous_text_body(ids, TOK)
        self.assertEqual(a,b)
