from types import MethodType

from streaming_vlm.utils.patch_trainer import compute_loss_logging_labels

from dataclasses import asdict
import transformers
from transformers import Trainer, AutoProcessor, HfArgumentParser, TrainingArguments, AutoConfig, logging

from streaming_vlm.utils.training_model import configure_streaming_model, find_resume_checkpoint, publish_final
from models import ModelArguments
from streaming_vlm.data.lmm_dataset import DataArguments, LMMDataset, EvalDataArguments

logger = logging.get_logger(__name__)


def build_sft_datasets(training_args, model_args, data_args, eval_data_args, processor, architecture):
    kwargs = {**asdict(data_args), **asdict(training_args), **asdict(model_args),
              "processor": processor, "model_architecture": architecture}
    train_dataset = LMMDataset(**kwargs)
    if training_args.eval_strategy == "no":
        return train_dataset, None
    if not eval_data_args.eval_annotation_paths:
        raise ValueError("Provide --eval_annotation_paths when evaluation is enabled")
    return train_dataset, LMMDataset(**kwargs, **asdict(eval_data_args))

if __name__ == "__main__":
    training_args, model_args, data_args, eval_data_args = HfArgumentParser((TrainingArguments, ModelArguments, DataArguments, EvalDataArguments)).parse_args_into_dataclasses()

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

    train_dataset, eval_dataset = build_sft_datasets(
        training_args, model_args, data_args, eval_data_args, processor, config.architectures[0]
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=train_dataset.data_collator,
        processing_class=processor
    )
    trainer.compute_loss = MethodType(compute_loss_logging_labels, trainer)
    # Pass specific path or False depending on whether resuming training
    trainer.train(resume_from_checkpoint=resume_ckpt if resume_ckpt else False)
    publish_final(trainer)
