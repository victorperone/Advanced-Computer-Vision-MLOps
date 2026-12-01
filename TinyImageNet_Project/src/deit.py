"""Initialize the Keras ViT from published timm DeiT weights."""

from math import isqrt

import keras
from keras.src.applications.convnext import LayerScale
import numpy as np
import tensorflow as tf

from src.models import PatchEncoder, Patches


def _resize_patch_kernel(kernel, target_shape):
    """Resize patch weights using the pseudoinverse of the image resize operator."""
    height, width = kernel.shape[:2]
    pixels = height * width
    basis = np.eye(pixels, dtype=np.float32).reshape(pixels, height, width, 1)
    resize = tf.image.resize(basis, target_shape, method="bilinear", antialias=True).numpy()
    inverse = np.linalg.pinv(resize.reshape(pixels, -1).astype(np.float64))
    reshaped = inverse @ kernel.reshape(pixels, -1)
    return reshaped.astype(kernel.dtype).reshape(*target_shape, *kernel.shape[2:])


def _resize_positions(positions, target_grid):
    width = positions.shape[-1]
    side = isqrt(len(positions))
    if side * side == len(positions):
        class_position = np.zeros((1, width), dtype=positions.dtype)
        grid = positions
    else:
        side = isqrt(len(positions) - 1)
        if side * side != len(positions) - 1:
            raise ValueError("DeiT positional weights need a square grid of patch tokens.")
        class_position, grid = positions[:1], positions[1:]
    resized = tf.image.resize(grid.reshape(side, side, width), target_grid,
                              method="bicubic", antialias=True).numpy()
    return np.concatenate([class_position, resized.reshape(-1, width).astype(positions.dtype)])


def load_deit_weights(model, path, *, include_head=False, adapt_backbone=False):
    from safetensors.numpy import load_file

    weights = load_file(path)
    patch_encoder = next(layer for layer in model.layers if isinstance(layer, PatchEncoder))
    width = patch_encoder.projection_dim
    patch_size = next(layer.patch_size for layer in model.layers if isinstance(layer, Patches))
    attention = [layer for layer in model.layers if isinstance(layer, keras.layers.MultiHeadAttention)]
    norms = [layer for layer in model.layers if isinstance(layer, keras.layers.LayerNormalization)]
    dense = [layer for layer in model.layers if isinstance(layer, keras.layers.Dense)]
    scales = [layer for layer in model.layers if isinstance(layer, LayerScale)]
    source_blocks = sum(key.startswith("blocks.") and key.endswith(".attn.qkv.weight") for key in weights)
    if source_blocks < len(attention) or (source_blocks != len(attention) and not adapt_backbone):
        raise ValueError("Checkpoint and model have different numbers of encoder blocks.")
    expected_scales = 2 * len(attention) if "blocks.0.ls1.gamma" in weights else 0
    if len(scales) != expected_scales:
        raise ValueError("Model and DeiT checkpoint use different layer scale layouts.")

    patch_kernel = weights["patch_embed.proj.weight"].transpose(2, 3, 1, 0)
    if patch_kernel.shape[2:] != (model.input_shape[-1], width):
        raise ValueError("Model and DeiT checkpoint use different patch channels or embedding widths.")
    if patch_kernel.shape[:2] != (patch_size, patch_size):
        if not adapt_backbone:
            raise ValueError("Model and DeiT checkpoint use different patch sizes.")
        patch_kernel = _resize_patch_kernel(patch_kernel, (patch_size, patch_size))
    positions = weights["pos_embed"][0]
    if adapt_backbone:
        target_grid = tuple(size // patch_size for size in model.input_shape[1:3])
        positions = _resize_positions(positions, target_grid)
    elif len(positions) == patch_encoder.num_patches:
        positions = np.concatenate([np.zeros((1, width), dtype=positions.dtype), positions])
    patch_encoder.projection.set_weights([patch_kernel.reshape(-1, width), weights["patch_embed.proj.bias"]])
    patch_encoder.cls_token.assign(weights["cls_token"])
    patch_encoder.position_embedding.set_weights([positions])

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

    norms[-1].set_weights(pair("norm"))
    if include_head:
        kernel, bias = pair("head")
        dense[-1].set_weights([kernel.T, bias])
    print(f"Initialized the ViT backbone from {path}.")
