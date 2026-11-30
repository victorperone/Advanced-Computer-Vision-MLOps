"""Model-aware prediction on native-resolution Tiny ImageNet batches."""

import numpy as np
import tensorflow as tf

from src.models import get_input_size, get_model_type
from src.pipeline import preprocess_images


def tta_augment(images):
    """Generate the original six geometric views."""
    height, width = tf.shape(images)[1], tf.shape(images)[2]

    def crop_and_resize(y_offset, x_offset, fraction):
        crop_h = tf.cast(tf.cast(height, tf.float32) * fraction, tf.int32)
        crop_w = tf.cast(tf.cast(width, tf.float32) * fraction, tf.int32)
        top = tf.cast(tf.cast(height - crop_h, tf.float32) * y_offset, tf.int32)
        left = tf.cast(tf.cast(width - crop_w, tf.float32) * x_offset, tf.int32)
        return tf.image.resize(images[:, top:top + crop_h, left:left + crop_w], (height, width))

    return [
        images, tf.image.flip_left_right(images),
        crop_and_resize(0.5, 0.5, 0.90),
        crop_and_resize(0.0, 0.0, 0.85),
        crop_and_resize(0.0, 1.0, 0.85),
        crop_and_resize(1.0, 0.5, 0.85),
    ]


def predict_validation(model, dataset, *, use_tta=False, preprocess=True):
    """Return float32 probabilities and integer labels in dataset order."""
    model_type = get_model_type(model) if preprocess else None
    size = get_input_size(model) if preprocess else None

    @tf.function(reduce_retracing=True)
    def predict_batch(images):
        return tf.cast(model(images, training=False), tf.float32)

    probabilities, targets = [], []
    for images, labels in dataset:
        if model.output_shape[-1] != labels.shape[-1]:
            raise ValueError("Checkpoint and validation dataset have different class counts.")
        if preprocess:
            images = preprocess_images(images, model_type, size)
        if use_tta:
            views = tta_augment(images)
            prediction = tf.add_n([predict_batch(view) for view in views]) / len(views)
        else:
            prediction = predict_batch(images)
        probabilities.append(prediction.numpy())
        targets.append(np.argmax(labels.numpy(), axis=1))
    if not probabilities:
        raise ValueError("No validation images were available for inference.")
    return np.concatenate(probabilities), np.concatenate(targets)


def validation_accuracy(probabilities, targets):
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Checkpoint returned non-finite validation probabilities.")
    return float(np.mean(np.argmax(probabilities, axis=1) == targets))
