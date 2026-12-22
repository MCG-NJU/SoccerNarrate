from streaming_vlm.inference.qwen2_5.vision_forward import streaming_visual_attention_forward,streaming_visual_block_forward, streaming_visual_encoder_forward
from streaming_vlm.inference.qwen2_5.language_forward import streaming_language_model_forward,streaming_text_flash_attn_forward,streaming_text_eager_attn_forward,streaming_text_decoder_layer_forward,_update_causal_mask
from streaming_vlm.inference.qwen2_5.model_forward import model_forward,qwen2_5_vl_forward,prepare_inputs_for_streaming_generation
from streaming_vlm.inference.qwen2_5.pos_emb import get_rope_index
from transformers import Qwen2_5_VLForConditionalGeneration
from transformers.modeling_flash_attention_utils import flash_attn_supports_top_left_mask
from types import MethodType
from streaming_vlm.inference.generate.streaming_generate_qwen import streaming_generate,_sample
from streaming_vlm.inference.generate.prepare_generation import prepare_multiturn_multimodal_inputs_for_generation
import os
# os.makedirs('./output_image', exist_ok=True) 

DURATION_SEC = 4
WINDOW_SIZE = 4 # Ensure WINDOW_SIZE is divisible by DURATION_SEC
OUT_FPS = 1
MAX_TOKEN_PER_DURATION = 30
MAX_PIXELS = 360 * 640

def configure_streaming_decoder(model, rope):
    """Qwen2-VL and 2.5-VL share the 4.57 decoder/cache contract, not their vision towers."""
    model.generate = MethodType(streaming_generate, model)
    model.prepare_inputs_for_generation = MethodType(prepare_multiturn_multimodal_inputs_for_generation, model)
    model._sample = MethodType(_sample, model)

    model.forward = MethodType(qwen2_5_vl_forward, model)
    model.model.forward = MethodType(model_forward, model.model)
    model.model.language_model.forward = MethodType(streaming_language_model_forward, model.model.language_model)
    model.model.language_model._update_causal_mask = MethodType(_update_causal_mask, model.model.language_model)
    for layer in model.model.language_model.layers:
        layer.forward = MethodType(streaming_text_decoder_layer_forward, layer)
        attn = layer.self_attn
        is_flash = attn.config._attn_implementation == "flash_attention_2"
        attn._flash_attn_uses_top_left_mask = flash_attn_supports_top_left_mask()
        attn.forward = MethodType(streaming_text_flash_attn_forward if is_flash else streaming_text_eager_attn_forward, attn)

    model.model.get_rope_index = MethodType(rope, model.model)
    return model


def convert_qwen2_5_to_streaming(model: Qwen2_5_VLForConditionalGeneration):
    configure_streaming_decoder(model, get_rope_index)
    model.model.visual.forward = MethodType(streaming_visual_encoder_forward, model.model.visual)
    for blk in model.model.visual.blocks:
        blk.forward = MethodType(streaming_visual_block_forward, blk)
        blk.attn.forward = MethodType(streaming_visual_attention_forward, blk.attn)

    return model 
