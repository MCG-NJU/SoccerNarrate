
from transformers import logging

import inspect
from transformers.trainer import _is_peft_model
from transformers.trainer import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from deepspeed import get_accelerator

logger = logging.get_logger(__name__)   

def compute_loss_logging_labels(self, model, inputs, return_outputs=False, num_items_in_batch=None):
    """
    How the loss is computed by Trainer. By default, all models return the loss in the first element.

    Subclass and override for custom behavior.
    """
    if (self.label_smoother is not None or self.compute_loss_func is not None) and "labels" in inputs:
        labels = inputs.pop("labels")
    else:
        labels = None
    if self.model_accepts_loss_kwargs:
        loss_kwargs = {}
        if num_items_in_batch is not None:
            loss_kwargs["num_items_in_batch"] = num_items_in_batch
        inputs = {**inputs, **loss_kwargs}
    if (not model.training and self.args.prediction_loss_only and self.args.use_liger_kernel
            and "labels" in inputs
            and self.model.forward.__module__ == "liger_kernel.transformers.model.qwen2_5_vl"
            and "skip_logits" in inspect.signature(self.model.forward).parameters):
        # Liger 0.8 defaults to materializing full eval logits and drops the global
        # num_items_in_batch denominator in that branch. Use the same fused CE as
        # training for loss-only evaluation; never suppress logits for prediction.
        inputs = {**inputs, "skip_logits": True, "use_cache": False}
    outputs = model(**inputs)
    
    # Save past state if it exists
    # TODO: this needs to be fixed and made cleaner later.
    if self.args.past_index >= 0:
        self._past = outputs[self.args.past_index]

    if labels is not None:
        unwrapped_model = self.accelerator.unwrap_model(model)
        if _is_peft_model(unwrapped_model):
            model_name = unwrapped_model.base_model.model._get_name()
        else:
            model_name = unwrapped_model._get_name()
        # User-defined compute_loss function
        if self.compute_loss_func is not None:
            loss = self.compute_loss_func(outputs, labels, num_items_in_batch=num_items_in_batch)
        elif model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
            loss = self.label_smoother(outputs, labels, shift_labels=True)
        else:
            loss = self.label_smoother(outputs, labels)
    else:
        if isinstance(outputs, dict) and "loss" not in outputs:
            raise ValueError(
                "The model did not return a loss from the inputs, only the following keys: "
                f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
            )
        # We don't use .loss here since the model may return tuples instead of ModelOutput.
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

    if (
        self.args.average_tokens_across_devices
        and (self.model_accepts_loss_kwargs or self.compute_loss_func)
        and num_items_in_batch is not None
    ):
        loss *= self.accelerator.num_processes

    # ModelOutput forbids item deletion (including Liger's fused-loss output).
    # The loss already owns its graph; release our output reference as a whole.
    if not return_outputs:
        outputs = None
    
    # Periodically clear the CUDA cache to reduce memory pressure
    # This helps reduce PyTorch allocator cache flush warnings
    if hasattr(self, '_step_count'):
        self._step_count += 1
    else:
        self._step_count = 1
    
    # Clear the cache every 10 steps, or adjust based on warning frequency
    # Decrease this value, for example to 5, if warnings are frequent
    if self._step_count % 10 == 0:
        get_accelerator().empty_cache()

    return (loss, outputs) if return_outputs else loss