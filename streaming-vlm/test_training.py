import inspect
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models
from transformers import (AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration,
                          Qwen2_5_VLProcessor, Qwen2TokenizerFast, Qwen2VLImageProcessor,
                          Trainer, TrainingArguments)

import train
from streaming_vlm.data import lmm_dataset as sft
from streaming_vlm.utils.training_model import configure_streaming_model, publish_final
from train_dpo import DPOArguments, DPOTrainer, _forward_logps


def tiny_model():
    text = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2,
                rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]})
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, out_hidden_size=32,
                  num_heads=4, patch_size=2, fullatt_block_indexes=[0])
    kwargs = {"text_config": text} if "text_config" in inspect.signature(Qwen2_5_VLConfig).parameters else text
    config = Qwen2_5_VLConfig(**kwargs, vision_config=vision, image_token_id=61,
                              video_token_id=62, vision_start_token_id=63)
    config._attn_implementation = "eager"
    return Qwen2_5_VLForConditionalGeneration(config)


class TrainingTests(unittest.TestCase):
    def test_resume_ignores_partial_checkpoints_and_accepts_no_run_name(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("checkpoint-2", "checkpoint-10", "checkpoint-12", "old/checkpoint-20"):
                checkpoint = root / name
                checkpoint.mkdir(parents=True)
                if name != "checkpoint-12":
                    (checkpoint / "trainer_state.json").write_text("{}")
            self.assertEqual(train.find_resume_checkpoint(None, root), str(root / "checkpoint-10"))
            self.assertEqual(train.find_resume_checkpoint("old", root / "new"), str(root / "old/checkpoint-20"))

    def test_eval_is_opt_in(self):
        for strategy in ("no", "steps"):
            args = TrainingArguments(output_dir=".", use_cpu=True, eval_strategy=strategy, report_to="none")
            with patch.object(train, "LMMDataset") as make:
                _, eval_set = train.build_sft_datasets(args, train.ModelArguments(), sft.DataArguments(),
                    sft.EvalDataArguments(eval_annotation_paths=["eval"] if strategy == "steps" else None),
                    None, "Qwen2.5")
                self.assertEqual(make.call_count, 1 if strategy == "no" else 2)
                self.assertEqual(eval_set is None, strategy == "no")

    def test_sft_no_extra_assistant_newline_and_first_unread_word(self):
        data = object.__new__(sft.LMMDataset)
        data.initial_fps_frames = data.streaming_fps_frames = int(sft.FPS)
        conversation = [{"role": "user", "content": [{"video": "game", "video_start": 0, "video_end": 2}, {}]},
                        {"role": "assistant", "content": [{"text_stream": [(0, 1, "good"), (1, 2, "pass")],
                                                           "qa_stream": [(1, 2, "What?", "Yes")]}]}]
        clip = torch.empty(2 * data.initial_fps_frames)
        with patch.object(sft, "_read_video_decord_plus", return_value=(clip, None, None)), \
                patch.object(sft, "_spatial_resize_video", side_effect=lambda x: x):
            turns, _ = data.preprocess_conversation_stream(conversation)
        self.assertEqual([t["content"][0]["text"] for t in turns if t["role"] == "assistant"],
                         ["good ...", "Yes\npass ..."])

    def test_sft_optional_component_wise_path_remap(self):
        data = object.__new__(sft.LMMDataset)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "clip").touch()
            source = root / "old"
            for path, env in (("clip", {"DATASET_PATH": d}), (str(source / "clip"),
                    {"VIDEO_PATH_PREFIX_FROM": str(source), "VIDEO_PATH_PREFIX_TO": d})):
                data.load_conversation = lambda _: [{"role": "user", "content": [{"type": "video", "video": path}]}]
                with patch.dict(os.environ, env, clear=True), patch.object(sft, "process_vision_info", return_value=(None, None)):
                    self.assertEqual(data.getitem(0, return_text=True)[0]["content"][0]["video"], str(root / "clip"))
            path = str(root / "older" / "clip")
            with patch.dict(os.environ, env, clear=True), self.assertRaisesRegex(ValueError, "not found"):
                data.getitem(0, return_text=True)

    def test_actual_multimodal_rope_and_selective_projection(self):
        model = tiny_model()
        configure_streaming_model(model, type(model).__name__)
        owner = model.model if hasattr(model.model, "get_rope_index") else model
        self.assertIs(owner.get_rope_index.__self__, owner)
        self.assertFalse(any(p.requires_grad for p in owner.visual.parameters()))
        inputs = dict(input_ids=torch.tensor([[3, 63, 62, 4, 5]]), video_grid_thw=torch.tensor([[1, 2, 2]]),
                      pixel_values_videos=torch.randn(4, 24), attention_mask=torch.ones(1, 5, dtype=torch.long))
        with patch.object(owner, "get_rope_index", wraps=owner.get_rope_index) as rope:
            logps, count = _forward_logps(model, inputs, torch.tensor([[-100, -100, -100, 4, 5]]))
            logps.sum().backward()
        rope.assert_called_once()
        self.assertEqual(count.tolist(), [2])
        self.assertIsNotNone(model.get_output_embeddings().weight.grad)

    def test_dpo_trainer_logs_the_optimized_loss(self):
        from copy import deepcopy
        model = tiny_model()
        ref = deepcopy(model).requires_grad_(False)
        row = {}
        for branch, tail in (("chosen", 5), ("rejected", 6)):
            row[branch + "_input_ids"] = torch.tensor([[2, 3, 4, tail]])
            row[branch + "_labels"] = torch.tensor([[-100, -100, 4, tail]])
        with tempfile.TemporaryDirectory() as d:
            args = TrainingArguments(output_dir=d, use_cpu=True, report_to="none", disable_tqdm=True,
                                     logging_steps=1, max_steps=1, save_strategy="no", remove_unused_columns=False)
            trainer = DPOTrainer(model=model, ref_model=ref, dpo_args=DPOArguments(), args=args,
                                 train_dataset=[row], data_collator=lambda rows: rows[0])
            trainer.train()
            log = next(entry for entry in trainer.state.log_history if "loss" in entry)
            self.assertAlmostEqual(log["loss"], log["dpo_loss"] + .5 * log["nll_loss"], places=3)
            self.assertAlmostEqual(log["nll_loss"], -log["chosen_logp_mean"], places=6)
            self.assertIn("rejected_logp_mean", log)
            self.assertAlmostEqual(log["reward_margin"], 0., places=6)

    def test_trainer_model_output_and_atomic_processor_export(self):
        model = tiny_model()
        tokenizer = Qwen2TokenizerFast(tokenizer_object=Tokenizer(models.BPE({"<|endoftext|>": 0}, [])))
        kwargs = {}
        if "video_processor" in inspect.signature(Qwen2_5_VLProcessor).parameters:
            from transformers import Qwen2VLVideoProcessor
            kwargs["video_processor"] = Qwen2VLVideoProcessor()
        processor = Qwen2_5_VLProcessor(image_processor=Qwen2VLImageProcessor(), tokenizer=tokenizer, **kwargs)
        with tempfile.TemporaryDirectory() as d:
            args = TrainingArguments(output_dir=d, use_cpu=True, report_to="none")
            trainer = Trainer(model=model, args=args, processing_class=processor)
            ids = torch.tensor([[2, 3, 4]])
            loss = train.compute_loss_logging_labels(trainer, model, {"input_ids": ids, "labels": ids})
            self.assertTrue(torch.isfinite(loss))
            final = Path(d, "final")
            with patch.object(trainer, "save_model", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    publish_final(trainer)
            with patch.object(trainer, "save_model"):
                with self.assertRaisesRegex(RuntimeError, "Incomplete final"):
                    publish_final(trainer)
            self.assertFalse(final.exists())
            publish_final(trainer)
            reloaded = type(model).from_pretrained(final, local_files_only=True)
            torch.testing.assert_close(reloaded.get_output_embeddings().weight, model.get_output_embeddings().weight)
            self.assertIsInstance(AutoProcessor.from_pretrained(final, use_fast=False, local_files_only=True),
                                  Qwen2_5_VLProcessor)
