import unittest
from unittest.mock import patch

import torch
import transformers
from packaging.version import Version

if Version(transformers.__version__) < Version("4.57"):
    raise unittest.SkipTest("The streaming inference cache requires Transformers 4.57 or newer")

from transformers import BatchFeature, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2VLConfig, Qwen2VLForConditionalGeneration
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor
from streaming_vlm.inference.generate.streaming_cache import StreamingCache
from streaming_vlm.inference.history import History, decode, join_turn, strip_pause
from streaming_vlm.inference.qwen2_5.patch_model import convert_qwen2_5_to_streaming
from streaming_vlm.inference.qwen2.patch_model import convert_qwen2_to_streaming
from streaming_vlm.inference.session import StreamingSession
from streaming_vlm.inference.streaming_args import StreamingArgs
from streaming_vlm.utils.get_qwen_range import set_token_id_map, TOKEN_IDS_DEFAULT
from test_get_qwen_range import SYSTEM, TOK, Tokenizer


class Processor:
    tokenizer = TOK

    def apply_chat_template(self, messages, **kwargs):
        return SYSTEM + "<|im_start|>previous text\n" + messages[0]["content"] + "<|im_end|>\n"


class FoldingTests(unittest.TestCase):
    def test_fold_retokenizes_word_and_newline_boundaries(self):
        h = History(Processor(), "cpu", "\nfor", 1, 1, None, None)
        prefix = h.set_previous(join_turn(h.previous["content"], "Barcelona"))
        rendered = Processor().apply_chat_template([h.previous])
        self.assertEqual(h.previous["content"], "\nfor Barcelona")
        self.assertEqual(prefix[0].tolist(), TOK.encode(rendered))
        self.assertIn(TOK.special[" Barcelona"], prefix[0].tolist())

    def test_silence_markers_length_stops_and_punctuation(self):
        for text, expected in [(" ...",""),("...",""),("it ...","it"),("it...","it"),
                               ("go right from","go right from"),("!","!"),("a ... b","a ... b")]:
            self.assertEqual(strip_pause(text),expected)
        for previous, turn, expected in [("","Piqué","Piqué"),("Piqué","Piqué","Piqué Piqué"),
                                         ("Piqué"," ...","Piqué"),("a ","b","a b"),("a"," b","a b"),
                                         ("a","!","a !")]:
            self.assertEqual(join_turn(previous,strip_pause(turn)),expected)

    def test_separate_text_video_windows_and_stable_prefix(self):
        spoken = ["Piqué", "Piqué", "", "for", "Barcelona", "it", "back", "!"]
        for text_round, visual_round in ((1,1), (2,4), (4,2)):
            h = History(Processor(), "cpu", "", text_round, visual_round, None, None)
            for i, words in enumerate(spoken):
                old = h.ids
                keep = h.advance(i)
                if keep is not None:
                    self.assertTrue(torch.equal(old[:,:keep],h.ids[:,:keep]))
                self.assertEqual(h.previous["content"]," ".join(w for w in spoken[:max(0,i-text_round+1)] if w))
                self.assertTrue(decode(TOK,h.ids).startswith(SYSTEM))
                self.assertEqual(len(h.retained_videos()),min(i,visual_round-1))
                self.assertEqual(decode(TOK,h.ids).count("<|im_start|>assistant\n"),min(i,text_round-1))
                prompt = TOK.encode(f"<|im_start|>user\nTime={i}<|vision_start|><|video_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n",return_tensors="pt")
                answer = TOK.encode(words+" ...<|im_end|>\n",return_tensors="pt")
                h.append(i,prompt,answer,words,{"video_index":i})

    @torch.inference_mode()
    def test_replay_changed_suffix_and_pre_vs_post_rope_keys(self):
        torch.manual_seed(7)
        text = dict(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2,
                    rope_scaling={"rope_type":"default","mrope_section":[2,1,1]})
        vision = dict(depth=1,hidden_size=32,intermediate_size=64,num_heads=4,out_hidden_size=32,
                      fullatt_block_indexes=[0])
        config = Qwen2_5_VLConfig(text_config=text,vision_config=vision)
        config._attn_implementation = "eager"
        model = convert_qwen2_5_to_streaming(Qwen2_5_VLForConditionalGeneration(config).eval())
        raw = []
        model.model.language_model.layers[0].self_attn.k_proj.register_forward_hook(lambda m,x,y: raw.append(y.clone()))
        def forward(full, cache, args):
            ids = torch.tensor([full])
            args.input_ids = ids
            return model(input_ids=ids[:,cache.get_seq_length():],attention_mask=torch.ones_like(ids),
                         streaming_args=args,past_key_values=cache,use_cache=True).logits
        for mode in ("shrink","append"):
            cache, args = StreamingCache(), StreamingArgs(mode)
            forward([5,6,7,8,9,10],cache,args)
            before_rope = raw[-1].view(1,6,2,8).transpose(1,2)
            self.assertEqual(torch.equal(cache.layers[0].keys,before_rope),mode=="shrink")
            wrong_context = cache.layers[1].values[:,:,4:].clone()
            cache.crop(2)
            args.last_cache_position = 1
            edited = [5,6,19,20,9,10]
            replay = forward(edited,cache,args)
            fresh = StreamingCache()
            reference = forward(edited,fresh,StreamingArgs(mode))
            torch.testing.assert_close(replay,reference[:,2:],rtol=3e-5,atol=2e-6)
            for l, r in zip(cache.layers,fresh.layers):
                torch.testing.assert_close(l.keys,r.keys,rtol=3e-5,atol=2e-6)
                torch.testing.assert_close(l.values,r.values,rtol=3e-5,atol=2e-6)
            self.assertFalse(torch.allclose(wrong_context,fresh.layers[1].values[:,:,4:]))
        # A caller's explicit processor may be reused across prompts of different
        # lengths. Scoping the implicit HF penalty must not mutate that object.
        custom = RepetitionPenaltyLogitsProcessor(1.05)
        for ids in ([5,6],[5,6,7,8]):
            model.generate(input_ids=torch.tensor([ids]), logits_processor=[custom], max_new_tokens=1,
                           pad_token_id=0, eos_token_id=1, do_sample=False)
            self.assertIsNone(custom.prompt_ignore_length)
        opts = dict(input_ids=torch.tensor([[5, 6]]), do_sample=False, max_new_tokens=1, pad_token_id=0,
                    eos_token_id=1, repetition_penalty=2., output_scores=True, return_dict_in_generate=True)
        default = model.generate(**opts).scores[0]
        whole = model.generate(**opts, repetition_penalty_scope="prompt").scores[0]
        torch.testing.assert_close(default, model.generate(**{**opts, "repetition_penalty": 1.}).scores[0])
        torch.testing.assert_close(whole, RepetitionPenaltyLogitsProcessor(2.)(opts["input_ids"], default))

    @torch.inference_mode()
    def test_video_suffix_replay_matches_full_prefill(self):
        tok = Tokenizer()
        tok.special = {s: i for i, s in enumerate((*tok.special, "Time"), 2)}
        set_token_id_map(tok)
        self.addCleanup(set_token_id_map, TOKEN_IDS_DEFAULT)

        class VideoProcessor(Processor):
            tokenizer = tok

            def apply_chat_template(self, messages, **kwargs):
                if messages[0]["role"] == "previous text":
                    return super().apply_chat_template(messages)
                return (SYSTEM + "<|im_start|>user\nTime=<|vision_start|><|video_pad|><|vision_end|>"
                        "<|im_end|>\n<|im_start|>assistant\n")

            def __call__(self, *, text, videos, return_tensors):
                return BatchFeature(dict(input_ids=tok.encode(text[0], return_tensors="pt"),
                                         video_grid_thw=torch.tensor([[1, 2, 2]]), pixel_values_videos=videos))

        torch.manual_seed(7)
        frames = [torch.randn(4, 24) for _ in range(4)]
        text = dict(vocab_size=768, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2,
                    rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]})
        ids = dict(vision_start_token_id=tok.special["<|vision_start|>"],
                   video_token_id=tok.special["<|video_pad|>"], image_token_id=1)
        for cls, model_cls, convert in ((Qwen2VLConfig, Qwen2VLForConditionalGeneration, convert_qwen2_to_streaming),
                (Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, convert_qwen2_5_to_streaming)):
            vision = dict(depth=1, patch_size=2, hidden_size=32, num_heads=4, embed_dim=32,
                          intermediate_size=64, out_hidden_size=32, fullatt_block_indexes=[0])
            config = cls(text_config=text, vision_config=vision, **ids)
            config._attn_implementation = "eager"
            model = convert(model_cls(config).eval())
            for mode in ("append", "shrink"):
                with self.subTest(model=cls.__name__, mode=mode):
                    sessions = [StreamingSession(model, VideoProcessor(), previous="", text_round=1, visual_round=2,
                                text_sink=1, text_window=3, pos_mode=mode, all_text=False, recompute=full)
                                for full in (False, True)]
                    encoded = [0, 0]
                    for i, teacher in enumerate(("for ...", "Barcelona ...", "", "next")):
                        for k, session in enumerate(sessions):
                            with patch.object(model.model, "get_video_features", wraps=model.model.get_video_features) as encode:
                                session.step(i, {"role": "user"}, frames[i],
                                             dict(max_new_tokens=2, do_sample=False, pad_token_id=0,
                                                  prefix_allowed_tokens_fn=lambda batch, tokens: tok.encode("X")),
                                             teacher_text=teacher)
                            encoded[k] += sum(len(call.args[1]) for call in encode.call_args_list)
                        self.assertTrue(torch.equal(sessions[0].history.ids, sessions[1].history.ids))
                        for cached, fresh in zip(sessions[0].cache.layers, sessions[1].cache.layers):
                            torch.testing.assert_close(cached.keys, fresh.keys, rtol=3e-5, atol=2e-6)
                            torch.testing.assert_close(cached.values, fresh.values, rtol=3e-5, atol=2e-6)
                    self.assertEqual(encoded[0], len(frames))
                    self.assertGreater(encoded[1], encoded[0])
