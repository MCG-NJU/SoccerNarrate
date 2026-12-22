"""Shared SFT/DPO model setup and final pretrained-model export."""
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

from accelerate.utils import broadcast_object_list
from streaming_vlm.inference.qwen2.pos_emb import get_rope_index as qwen2_rope
from streaming_vlm.inference.qwen2_5.pos_emb import get_rope_index as qwen2_5_rope
from streaming_vlm.inference.qwen3.pos_emb import get_rope_index as qwen3_rope


def find_resume_checkpoint(run_name, output_dir):
    """Prefer complete checkpoints in this output; retain the older named-run layout."""
    root = Path(output_dir).resolve()
    candidates = [root]
    if run_name and root.parent.is_dir():
        candidates.extend(sorted((p for p in root.parent.iterdir() if p != root and p.is_dir()
                                  and p.name.startswith(run_name)), reverse=True))
    for run in candidates:
        complete = (p for p in run.glob("checkpoint-*") if p.name[11:].isdigit()
                    and (p / "trainer_state.json").is_file())
        latest = max(complete, key=lambda p: int(p.name[11:]), default=None)
        if latest is not None:
            return str(latest)
    return None


def configure_streaming_model(model, architecture):
    # Older Transformers calls the wrapper's method; 4.57 calls the multimodal base.
    owner = model.model if hasattr(getattr(model, "model", None), "get_rope_index") else model
    if "Qwen2_5" in architecture or "Qwen2.5" in architecture:
        rope = qwen2_5_rope
    else:
        implementation = qwen3_rope if "Qwen3" in architecture else qwen2_rope

        def rope(self, input_ids=None, image_grid_thw=None, video_grid_thw=None, attention_mask=None):
            # Qwen2-VL passes the mask positionally (no seconds-per-grid argument).
            return implementation(self, input_ids, image_grid_thw, video_grid_thw, attention_mask=attention_mask)

    owner.get_rope_index = MethodType(rope, owner)
    owner.visual.requires_grad_(False)


def publish_final(trainer):
    """Gather on every rank, then publish the complete model and processor by rename."""
    root = Path(trainer.args.output_dir)
    main = trainer.is_world_process_zero()
    with TemporaryDirectory(prefix=".final-", dir=root) if main else nullcontext() as staging:
        path = Path(broadcast_object_list([staging])[0])
        trainer.save_model(str(path))  # Includes processing_class; gathering ZeRO weights is collective.
        trainer.accelerator.wait_for_everyone()
        if main:
            weights = []
            for name in ("model.safetensors", "pytorch_model.bin"):
                if (path / name).is_file():
                    weights = [name]
                    break
                index = path / (name + ".index.json")
                if index.is_file():
                    weights = set(json.loads(index.read_text())["weight_map"].values())
                    break
            required = ["config.json", "tokenizer_config.json", "preprocessor_config.json", *weights]
            if not weights or not all((path / f).is_file() and (path / f).stat().st_size for f in required):
                raise RuntimeError("Incomplete final model or processor; enable weight gathering for ZeRO-3.")
            path.rename(root / "final")
