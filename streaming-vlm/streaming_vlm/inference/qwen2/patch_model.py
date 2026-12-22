from streaming_vlm.inference.qwen2.pos_emb import get_rope_index
from streaming_vlm.inference.qwen2_5.patch_model import configure_streaming_decoder


def convert_qwen2_to_streaming(model):
    # The stock 4.57 Qwen2 tower already encodes each temporal grid independently.
    return configure_streaming_decoder(model, get_rope_index)
