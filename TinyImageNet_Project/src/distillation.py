"""Train the existing classifier with a frozen teacher on the same image views."""

import keras
import tensorflow as tf

from src.models import get_input_size, get_model_type
from src.pipeline import IMAGENET_MEAN, IMAGENET_STD, TRANSFER_MODELS, preprocess_images


class DistilledClassifier(keras.Model):
    def __init__(self, student, teacher, *, temperature=2.0, teacher_weight=0.6):
        super().__init__(name=f"{student.name}_distillation")
        if temperature <= 0 or not 0 <= teacher_weight <= 1:
            raise ValueError("Distillation needs a positive temperature and teacher weight in [0, 1].")
        if student.output_shape[-1] != teacher.output_shape[-1]:
            raise ValueError("Teacher and student class counts differ.")

        self.student = student
        self.teacher = teacher
        self.teacher.trainable = False
        self.student_type = get_model_type(student)
        self.teacher_type = get_model_type(teacher)
        self.teacher_size = get_input_size(teacher)
        self.temperature = temperature
        self.teacher_weight = teacher_weight
        self.distillation_loss = keras.metrics.Mean(name="distillation_loss")

    def call(self, inputs, training=False):
        return self.student(inputs, training=training)

    def _log_soft_targets(self, probabilities):
        log_probs = tf.math.log(tf.maximum(tf.cast(probabilities, tf.float32), 1e-7))
        return tf.nn.log_softmax(log_probs / self.temperature)

    def train_step(self, data):
        images, labels, sample_weights = keras.utils.unpack_x_y_sample_weight(data)
        raw = tf.cast(images, tf.float32)
        if self.student_type not in TRANSFER_MODELS:
            raw = (raw * IMAGENET_STD + IMAGENET_MEAN) * 255.0
        teacher_inputs = preprocess_images(raw, self.teacher_type, self.teacher_size)
        teacher_log = self._log_soft_targets(self.teacher(teacher_inputs, training=False))
        teacher_probs = tf.exp(teacher_log)

        variables = self.student.trainable_variables
        scaled_optimizer = isinstance(self.optimizer, keras.mixed_precision.LossScaleOptimizer)
        with tf.GradientTape() as tape:
            probabilities = self(images, training=True)
            label_loss = self.compiled_loss(
                labels, probabilities, sample_weights, regularization_losses=self.student.losses,
            )
            student_log = self._log_soft_targets(probabilities)
            per_image = tf.reduce_sum(teacher_probs * (teacher_log - student_log), axis=-1)
            if sample_weights is not None:
                per_image *= tf.cast(sample_weights, tf.float32)
            teacher_loss = tf.reduce_mean(per_image) * self.temperature**2
            loss = (1 - self.teacher_weight) * label_loss + self.teacher_weight * teacher_loss
            scaled_loss = self.optimizer.get_scaled_loss(loss) if scaled_optimizer else loss

        gradients = tape.gradient(scaled_loss, variables)
        if scaled_optimizer:
            gradients = self.optimizer.get_unscaled_gradients(gradients)
        self.optimizer.apply_gradients(zip(gradients, variables))
        self.compiled_metrics.update_state(labels, probabilities, sample_weights)
        self.distillation_loss.update_state(teacher_loss)
        return {metric.name: metric.result() for metric in self.metrics}

    def test_step(self, data):
        images, labels, sample_weights = keras.utils.unpack_x_y_sample_weight(data)
        probabilities = self(images, training=False)
        self.compiled_loss(labels, probabilities, sample_weights, regularization_losses=self.student.losses)
        self.compiled_metrics.update_state(labels, probabilities, sample_weights)
        return {metric.name: metric.result() for metric in self.metrics if metric is not self.distillation_loss}

    def save(self, filepath, *args, **kwargs):
        """Export the ordinary student classifier for existing inference tools."""
        return self.student.save(filepath, *args, **kwargs)
