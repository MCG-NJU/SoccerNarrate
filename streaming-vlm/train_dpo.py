from dataclasses import asdict, dataclass
from contextlib import contextmanager
import inspect
from typing import Optional
import transformers
from transformers import Trainer, AutoProcessor, HfArgumentParser, TrainingArguments, AutoConfig, logging

from streaming_vlm.utils.training_model import configure_streaming_model, find_resume_checkpoint, publish_final
import torch
import torch.nn.functional as F
from models import ModelArguments
from streaming_vlm.data.lmm_dataset_dpo import DataArguments, LMMDataset, EvalDataArguments

logger = logging.get_logger(__name__)

@contextmanager
def _temporary_unset_hf_deepspeed_config():
    """
    When using DeepSpeed ZeRO-3, HF sets a global HfDeepSpeedConfig weakref that makes *all*
    subsequent `from_pretrained` calls load params as ZeRO-3 partitioned 1D shards.

    That's fine for the *training* model (it will be wrapped by DeepSpeed engine), but it breaks
    running an auxiliary `ref_model` forward directly (e.g., embedding weight becomes 1D).
    """
    try:
        from transformers.integrations import deepspeed as hf_deepspeed
    except Exception:
        yield
        return

    weak_ref = getattr(hf_deepspeed, "_hf_deepspeed_config_weak_ref", None)
    cfg_obj = weak_ref() if weak_ref is not None else None
    if cfg_obj is None:
        yield
        return

    hf_deepspeed.unset_hf_deepspeed_config()
    try:
        yield
    finally:
        hf_deepspeed.set_hf_deepspeed_config(cfg_obj)


@dataclass
class DPOArguments:
    beta: float = 0.1
    ref_model_name_or_path: Optional[str] = None
    length_norm: bool = False
    nll_weight: float = 0.5


def _fill_shared_vision_inputs(chosen_inputs: dict, rejected_inputs: dict) -> None:
    """Share vision tensors between chosen/rejected to avoid duplicating large video tensors."""
    shared_keys = (
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
        "second_per_grid_ts",
    )
    for k in shared_keys:
        if k not in rejected_inputs and k in chosen_inputs:
            rejected_inputs[k] = chosen_inputs[k]


def _forward_logps(model, model_inputs, labels):
    """Project only hidden states preceding at least one supervised token (including EOS)."""
    targets = labels[:, 1:]
    mask = targets.ne(-100)
    lengths = mask.sum(1)
    if (lengths == 0).any():
        raise ValueError("Every DPO example needs at least one supervised target per branch")
    positions = mask.any(0).nonzero(as_tuple=True)[0]
    base = getattr(model, "module", model)
    if hasattr(base, "get_output_embeddings") and "logits_to_keep" not in inspect.signature(base.forward).parameters:
        # Older Qwen wrappers have no logits_to_keep. Keep their *multimodal*
        # forward (including distributed wrappers), slicing just before projection.
        head = base.get_output_embeddings()
        with head.register_forward_pre_hook(lambda _, args: (args[0].index_select(1, positions),)):
            logits = model(**model_inputs, use_cache=False).logits
    else:
        logits = model(**model_inputs, use_cache=False, logits_to_keep=positions).logits
    if logits is None or logits.shape[:2] != (labels.shape[0], positions.numel()):
        raise RuntimeError("DPO requires selective logits; disable Liger fused_linear_cross_entropy")
    selected = targets.index_select(1, positions)
    nll = F.cross_entropy(logits.float().transpose(1, 2), selected, ignore_index=-100, reduction="none")
    return -nll.sum(1), lengths


def preference_loss(chosen, rejected, ref_chosen, ref_rejected, chosen_lengths, rejected_lengths,
                    *, beta, length_norm, nll_weight):
    cden, rden = chosen_lengths.clamp(min=1), rejected_lengths.clamp(min=1)
    chosen_mean, rejected_mean = chosen / cden, rejected / rden
    cr, rr = chosen - ref_chosen, rejected - ref_rejected
    if length_norm:
        cr, rr = cr / cden, rr / rden
    margins = beta * (cr - rr)
    dpo = -F.logsigmoid(margins).mean()
    nll = -chosen_mean.mean()
    return dpo + nll_weight * nll, margins, dict(
        dpo_loss=dpo, nll_loss=nll, chosen_logp_mean=chosen_mean.mean(),
        rejected_logp_mean=rejected_mean.mean(), reward_margin=margins.mean())


def metric_totals(values, cpu_group=None):
    vector = torch.stack([value.detach().cpu() for value in values])
    if cpu_group is not None:
        torch.distributed.all_reduce(vector, group=cpu_group)
    return vector


class DPOTrainer(Trainer):
    def __init__(self, *, ref_model, dpo_args, **kwargs):
        if dpo_args.beta <= 0 or dpo_args.nll_weight < 0:
            raise ValueError("beta must be positive and nll_weight nonnegative")
        super().__init__(**kwargs)
        self.ref_model = ref_model.eval()
        self.dpo_args = dpo_args
        self.model_accepts_loss_kwargs = False  # Trainer must scale our per-example mean over accumulation.
        self.label_names = ["chosen_labels", "rejected_labels"]
        self._dpo_metrics = {}
        self.dpo_metric_group = None
        dist = torch.distributed
        if dist.is_initialized() and dist.get_world_size() > 1:
            self.dpo_metric_group = dist.new_group(backend="gloo")

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        chosen = {k.removeprefix("chosen_"): v for k, v in inputs.items() if k.startswith("chosen_")}
        rejected = {k.removeprefix("rejected_"): v for k, v in inputs.items() if k.startswith("rejected_")}
        cl, rl = chosen.pop("labels"), rejected.pop("labels")
        _fill_shared_vision_inputs(chosen, rejected)
        if next(self.ref_model.parameters()).device != cl.device:
            self.ref_model.to(cl.device)
        with torch.no_grad():
            rc, _ = _forward_logps(self.ref_model, chosen, cl)
            rr, _ = _forward_logps(self.ref_model, rejected, rl)
        c, cn = _forward_logps(model, chosen, cl)
        r, rn = _forward_logps(model, rejected, rl)
        cfg = self.dpo_args
        loss, margins, metrics = preference_loss(c, r, rc, rr, cn, rn, beta=cfg.beta,
                                                 length_norm=cfg.length_norm, nll_weight=cfg.nll_weight)
        phase = "train" if model.training else "eval"
        with torch.no_grad():
            totals = self._dpo_metrics.setdefault(phase, {})
            for k, value in {**metrics, "count": loss.new_ones(())}.items():
                totals[k] = totals.get(k, 0) + value.detach() * len(c)
        return (loss, {"dpo_logits": margins}) if return_outputs else loss

    def log(self, logs, start_time=None):
        phase = "eval" if "eval_loss" in logs else "train" if "loss" in logs else None
        if phase in self._dpo_metrics:
            totals = self._dpo_metrics.pop(phase)
            values = metric_totals(totals.values(), self.dpo_metric_group)
            totals = dict(zip(totals, values.tolist()))
            count = totals.pop("count")
            prefix = "eval_" if phase == "eval" else ""
            logs.update({prefix + k: v/count for k, v in totals.items()})
        super().log(logs, start_time)


if __name__ == "__main__":
    training_args, model_args, data_args, eval_data_args, dpo_args = HfArgumentParser(
        (TrainingArguments, ModelArguments, DataArguments, EvalDataArguments, DPOArguments)
    ).parse_args_into_dataclasses()
    # DPO dataset provides keys like `chosen_input_ids`/`rejected_input_ids`.
    # The default `remove_unused_columns=True` would drop them all (not in model.forward signature),
    # resulting in an empty batch before `compute_loss_dpo` sees the inputs.
    training_args.remove_unused_columns = False

    resume_ckpt = find_resume_checkpoint(training_args.run_name, training_args.output_dir)

    config = AutoConfig.from_pretrained(model_args.pretrained_model_name_or_path, trust_remote_code=True)
    model = getattr(transformers, config.architectures[0]).from_pretrained(
            model_args.pretrained_model_name_or_path, 
            torch_dtype="auto", attn_implementation='flash_attention_2'
        )
    configure_streaming_model(model, config.architectures[0])

    processor = AutoProcessor.from_pretrained(
        model_args.pretrained_model_name_or_path,
        padding_side='right',
        trust_remote_code=True,
    )

    ref_path = dpo_args.ref_model_name_or_path or model_args.pretrained_model_name_or_path
    # NOTE: With ZeRO-3 enabled, `from_pretrained` will otherwise create a partitioned ref_model
    # (embedding weight becomes 1D), and calling `ref_model(...)` directly will crash:
    #   RuntimeError: 'weight' must be 2-D
    with _temporary_unset_hf_deepspeed_config():
        ref_model = getattr(transformers, config.architectures[0]).from_pretrained(
            ref_path,
            torch_dtype="auto",
            attn_implementation='flash_attention_2'
        )
    configure_streaming_model(ref_model, config.architectures[0])
    ref_model.requires_grad_(False).eval()
    if training_args.use_liger_kernel:
        # Liger 0.8's SFT fused forward ignores logits_to_keep without labels.
        # Keep Liger RoPE/norm/MLP on BOTH models and the native selective HF head.
        from liger_kernel.transformers import _apply_liger_kernel_to_instance
        kernel_config = {**(getattr(training_args, "liger_kernel_config", None) or {}),
                         "fused_linear_cross_entropy": False}
        _apply_liger_kernel_to_instance(model=ref_model, **kernel_config)
        if hasattr(training_args, "liger_kernel_config"):
            training_args.liger_kernel_config = kernel_config
        else:
            # Older Trainer applies Liger without forwarding configuration.
            _apply_liger_kernel_to_instance(model=model, **kernel_config)
            training_args.use_liger_kernel = False

    train_dataset = LMMDataset(
        **asdict(data_args),
        **asdict(training_args),
        **asdict(model_args),
        processor=processor,
        model_architecture=config.architectures[0],
    )
    eval_dataset = LMMDataset(
        **asdict(data_args),
        **asdict(eval_data_args),
        **asdict(training_args),
        **asdict(model_args),
        processor=processor,
        model_architecture=config.architectures[0],
    ) if training_args.eval_strategy != "no" and eval_data_args.eval_annotation_paths else None
    trainer = DPOTrainer(
        ref_model=ref_model, dpo_args=dpo_args,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=train_dataset.data_collator,
        processing_class=processor
    )
    try:
        trainer.train(resume_from_checkpoint=resume_ckpt or False)
        publish_final(trainer)
    finally:
        if trainer.dpo_metric_group is not None:
            torch.distributed.destroy_process_group(trainer.dpo_metric_group)
