"""Generate Grad-CAM or attention rollout figures for saved models."""

import argparse
from pathlib import Path

import keras
from matplotlib import colormaps
from matplotlib.figure import Figure
import numpy as np
import tensorflow as tf

from src.data_loader import IMAGE_SUFFIXES
from src.models import Patches, get_backbone, get_input_size, get_model_type, load_checkpoint
from src.pipeline import preprocess_images, read_image
from src.utils import add_config_arguments, configure_runtime, load_config


def find_last_conv_layer(model):
    """Find the last convolution with a spatial feature map."""
    backbone = get_backbone(model)
    layers = backbone.layers if backbone is not None else model.layers
    conv_types = (keras.layers.Conv2D, keras.layers.DepthwiseConv2D, keras.layers.SeparableConv2D)
    for layer in reversed(layers):
        if isinstance(layer, conv_types) and layer.output.shape[1:3] != (1, 1):
            return layer.name
    raise ValueError(f"No spatial convolution found in {model.name}.")


def _saliency_map(values, image):
    values = tf.cast(values, tf.float32)
    values = tf.math.divide_no_nan(values, tf.reduce_max(values))
    return tf.image.resize(values[..., None], image.shape[:2])[..., 0].numpy()


def compute_gradcam(model, image, class_idx=None, layer_name=None):
    """Explain a selected class using gradients of its pre-softmax score."""
    layer_name = layer_name or find_last_conv_layer(model)
    backbone = get_backbone(model)
    classifier = model.layers[-1]

    if backbone is None:
        extractor = keras.Model(
            model.inputs, [model.get_layer(layer_name).output, classifier.input],
        )
    else:
        prefix = keras.Model(model.inputs, backbone.get_input_at(0))
        extractor = keras.Model(backbone.inputs, [backbone.get_layer(layer_name).output, backbone.output])
        head = model.layers[model.layers.index(backbone) + 1:-1]

    batch = tf.convert_to_tensor(image[None], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(batch)
        if backbone is None:
            feature_map, features = extractor(batch, training=False)
        else:
            feature_map, features = extractor(prefix(batch, training=False), training=False)
            for layer in head:
                features = layer(features, training=False)
        probabilities = classifier(features, training=False)[0]
        if class_idx is None:
            class_idx = int(tf.argmax(probabilities))
        logits = tf.linalg.matvec(tf.cast(classifier.kernel, tf.float32), tf.cast(features[0], tf.float32), transpose_a=True)
        if classifier.use_bias:
            logits += tf.cast(classifier.bias, tf.float32)
        score = logits[class_idx]

    gradients = tape.gradient(score, feature_map)
    if gradients is None:
        raise ValueError(f"Layer {layer_name} is disconnected from the classifier.")
    weights = tf.reduce_mean(tf.cast(gradients[0], tf.float32), axis=(0, 1))
    heatmap = tf.nn.relu(tf.reduce_sum(tf.cast(feature_map[0], tf.float32) * weights, axis=-1))
    return _saliency_map(heatmap, image), class_idx, float(probabilities[class_idx])


def compute_attention_rollout(model, image):
    """Compose attention matrices from the actual input of each ViT block."""
    attention_layers = [layer for layer in model.layers if isinstance(layer, keras.layers.MultiHeadAttention)]
    if not attention_layers:
        raise ValueError(f"No attention blocks found in {model.name}.")
    queries = [
        layer.input[0] if isinstance(layer.input, (tuple, list)) else layer.input
        for layer in attention_layers
    ]
    probe = keras.Model(model.inputs, [*queries, model.output])
    *encoded_inputs, probabilities = probe(tf.convert_to_tensor(image[None]), training=False)
    probabilities = probabilities[0]
    class_idx = int(tf.argmax(probabilities))

    tokens = encoded_inputs[0].shape[1]
    identity = tf.eye(tokens)
    rollout = identity
    for layer, encoded in zip(attention_layers, encoded_inputs):
        _, scores = layer(encoded, encoded, return_attention_scores=True, training=False)
        scores = tf.reduce_mean(tf.cast(scores[0], tf.float32), axis=0) + identity
        scores /= tf.reduce_sum(scores, axis=1, keepdims=True)
        rollout = scores @ rollout

    patch_size = next(layer.patch_size for layer in model.layers if isinstance(layer, Patches))
    grid = tuple(dimension // patch_size for dimension in image.shape[:2])
    heatmap = tf.reshape(rollout[0, 1:], grid)
    return _saliency_map(heatmap, image), class_idx, float(probabilities[class_idx])


def overlay_heatmap(image_raw, heatmap, alpha=0.45):
    image = np.asarray(image_raw, dtype=np.float32) / 255
    colors = colormaps["jet"](heatmap)[..., :3]
    return np.clip((1 - alpha) * image + alpha * colors, 0, 1)


def run_gradcam(model_path, image_path=None, num_random=5, cfg=None):
    cfg = cfg or load_config("desktop")
    configure_runtime(cfg)
    model = load_checkpoint(model_path)
    model_type = get_model_type(model)
    size = get_input_size(model)
    val_root = Path(cfg["val_dir"])
    names = sorted(p.name for p in val_root.iterdir() if p.is_dir()) if val_root.is_dir() else []
    if image_path is not None:
        paths = [Path(image_path)]
    else:
        images = sorted(path for path in val_root.glob("*/*")
                        if path.suffix.lower() in IMAGE_SUFFIXES)
        if not images or num_random < 1:
            raise ValueError("At least one validation image is required.")
        rng = np.random.default_rng(cfg.get("seed", 42))
        indices = rng.choice(len(images), size=min(num_random, len(images)), replace=False)
        paths = [images[i] for i in indices]

    fig = Figure(figsize=(11, 3.6 * len(paths)))
    axes = fig.subplots(len(paths), 3, squeeze=False)
    explain = compute_attention_rollout if model_type == "vit" else compute_gradcam
    method = "Attention rollout" if model_type == "vit" else "Grad-CAM"
    for path, row in zip(paths, axes):
        raw = read_image(path, cfg["img_size"])
        model_input = preprocess_images(raw, model_type, size).numpy()
        heatmap, predicted, confidence = explain(model, model_input)
        heatmap = tf.image.resize(heatmap[..., None], raw.shape[:2])[..., 0].numpy()
        class_name = names[predicted] if predicted < len(names) else str(predicted)
        panels = [
            (tf.cast(raw, tf.uint8), f"Original · {path.parent.name}"),
            (heatmap, f"{method} · {class_name} ({confidence:.1%})"),
            (overlay_heatmap(raw, heatmap), "Overlay"),
        ]
        for axis, (panel, title) in zip(row, panels):
            axis.imshow(panel, cmap="jet")
            axis.set_title(title)
            axis.axis("off")

    output = Path(cfg["logs_dir"]) / "evaluation" / Path(model_path).stem / "gradcam_samples.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=120, bbox_inches="tight")
    print(f"Saliency figure saved to {output}")
    return output


def main():
    parser = add_config_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--num-random", type=int, default=5)
    args = parser.parse_args()
    run_gradcam(args.model, args.image, args.num_random, load_config(args.profile, args.config))


if __name__ == "__main__":
    main()
