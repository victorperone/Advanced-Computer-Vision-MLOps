"""Initialize the Keras ViT from the published timm DeiT III weights."""

import keras
from keras.src.applications.convnext import LayerScale
import numpy as np

from src.models import PatchEncoder


def load_deit_weights(model, path, *, include_head=False):
    from safetensors.numpy import load_file

    weights = load_file(path)
    patch_encoder = next(layer for layer in model.layers if isinstance(layer, PatchEncoder))
    width = patch_encoder.projection_dim

    patch_kernel = weights["patch_embed.proj.weight"].transpose(2, 3, 1, 0).reshape(-1, width)
    patch_encoder.projection.set_weights([patch_kernel, weights["patch_embed.proj.bias"]])
    patch_encoder.cls_token.assign(weights["cls_token"])
    positions = weights["pos_embed"][0]
    if len(positions) == patch_encoder.num_patches:
        positions = np.concatenate([np.zeros((1, width), dtype=positions.dtype), positions])
    patch_encoder.position_embedding.set_weights([positions])

    attention = [layer for layer in model.layers if isinstance(layer, keras.layers.MultiHeadAttention)]
    norms = [layer for layer in model.layers if isinstance(layer, keras.layers.LayerNormalization)]
    dense = [layer for layer in model.layers if isinstance(layer, keras.layers.Dense)]
    scales = [layer for layer in model.layers if isinstance(layer, LayerScale)]
    expected_scales = 2 * len(attention) if "blocks.0.ls1.gamma" in weights else 0
    if len(scales) != expected_scales:
        raise ValueError("Model and DeiT checkpoint use different layer scale layouts.")

    def pair(prefix):
        return [weights[f"{prefix}.weight"], weights[f"{prefix}.bias"]]

    for idx, layer in enumerate(attention):
        prefix = f"blocks.{idx}"
        heads = layer.get_config()["num_heads"]
        key_dim = width // heads
        qkv_weights = np.split(weights[f"{prefix}.attn.qkv.weight"], 3)
        qkv_biases = np.split(weights[f"{prefix}.attn.qkv.bias"], 3)
        projection = []
        for kernel, bias in zip(qkv_weights, qkv_biases):
            projection.extend([kernel.T.reshape(width, heads, key_dim), bias.reshape(heads, key_dim)])
        projection.extend([
            weights[f"{prefix}.attn.proj.weight"].T.reshape(heads, key_dim, width),
            weights[f"{prefix}.attn.proj.bias"],
        ])
        layer.set_weights(projection)
        norms[2 * idx].set_weights(pair(f"{prefix}.norm1"))
        norms[2 * idx + 1].set_weights(pair(f"{prefix}.norm2"))
        for offset in range(2):
            kernel, bias = pair(f"{prefix}.mlp.fc{offset + 1}")
            dense[2 * idx + offset].set_weights([kernel.T, bias])
            if scales:
                scales[2 * idx + offset].set_weights([weights[f"{prefix}.ls{offset + 1}.gamma"]])

    if f"blocks.{len(attention)}.norm1.weight" in weights:
        raise ValueError("Checkpoint and model have different numbers of encoder blocks.")
    norms[-1].set_weights(pair("norm"))
    if include_head:
        kernel, bias = pair("head")
        dense[-1].set_weights([kernel.T, bias])
    print(f"Initialized the ViT backbone from {path}.")
