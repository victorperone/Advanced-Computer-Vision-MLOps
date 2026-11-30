"""Model builders and compatibility with historical Keras checkpoints."""

import json
from zipfile import BadZipFile, ZipFile

import keras
import tensorflow as tf
from keras import layers


# ===========================================================================
# SECTION 1 — SHARED UTILITY LAYERS
# ===========================================================================


def residual_block(x, filters, kernel_size=3, stride=1):
    """Residual block with a projection shortcut when the shape changes."""
    shortcut = x

    x = layers.Conv2D(
        filters, kernel_size,
        strides=stride, padding="same", use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        filters, kernel_size,
        strides=1, padding="same", use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)

    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(
            filters, 1,
            strides=stride, padding="same", use_bias=False
        )(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)
    return x


def se_block(x, reduction=4):
    """
    Squeeze-and-Excitation channel attention block.

    Learns to weight each channel by its global importance.
    Adds ~0.5% parameters but consistently improves accuracy by
    recalibrating feature map channels.

    How it works:
        1. Global average pool → scalar per channel (squeeze)
        2. Two Dense layers learn channel importance weights
        3. Multiply original feature map by learned weights (excitation)

    This is the same mechanism used in EfficientNet's MBConv blocks.
    Adding it to the last two ResNet stages gives the model the ability
    to suppress irrelevant channels and amplify discriminative ones.
    """
    n_filters = x.shape[-1]
    # Squeeze: global context per channel
    se = layers.GlobalAveragePooling2D(keepdims=True)(x)
    # Excitation: two FC layers with bottleneck
    se = layers.Conv2D(
        max(1, n_filters // reduction), 1, activation="relu"
    )(se)
    se = layers.Conv2D(n_filters, 1, activation="sigmoid")(se)
    # Scale original feature map
    return layers.Multiply()([x, se])


@keras.utils.register_keras_serializable(package="TinyImageNet")
class Patches(layers.Layer):
    """Split an image into non-overlapping patches."""

    def __init__(self, patch_size, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dims = patches.shape[-1]
        patches = tf.reshape(patches, [batch_size, -1, patch_dims])
        return patches

    def get_config(self):
        config = super().get_config()
        config.update({"patch_size": self.patch_size})
        return config


@keras.utils.register_keras_serializable(package="TinyImageNet")
class PatchEncoder(layers.Layer):
    """Project patches to embedding dim and add positional encoding."""

    def __init__(self, num_patches, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches    = num_patches
        self.projection_dim = projection_dim
        self.projection     = layers.Dense(units=projection_dim, dtype=self.dtype_policy)
        self.position_embedding = layers.Embedding(
            input_dim=num_patches + 1,
            output_dim=projection_dim,
            dtype=self.dtype_policy,
        )
        self.cls_token = self.add_weight(
            name="cls_token",
            shape=(1, 1, projection_dim),
            initializer="random_normal",
            trainable=True,
        )

    def call(self, patch):
        batch_size       = tf.shape(patch)[0]
        patch_embeddings = self.projection(patch)
        cls_tokens       = tf.repeat(self.cls_token, repeats=batch_size, axis=0)
        patch_embeddings = tf.concat([cls_tokens, patch_embeddings], axis=1)
        positions        = tf.range(
            start=0, limit=self.num_patches + 1, delta=1
        )
        return patch_embeddings + self.position_embedding(positions)

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_patches":    self.num_patches,
            "projection_dim": self.projection_dim,
        })
        return config


# ===========================================================================
# SECTION 2 — ARCHITECTURE BUILDERS
# ===========================================================================


def build_baseline_resnet(
    input_shape=(64, 64, 3),
    num_classes=200,
    base_filters=64,
    dropout_rate=0.3,
):
    """Build a scratch ResNet with SE attention on its last two stages."""
    inputs = keras.Input(shape=input_shape)

    # Stem — larger kernel than usual for 64×64 inputs
    x = layers.Conv2D(base_filters, 3, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    # Stage 1 — no downsampling
    x = residual_block(x, filters=base_filters, stride=1)

    # Stage 2 — 2 blocks, downsample
    x = residual_block(x, filters=base_filters * 2, stride=2)
    x = residual_block(x, filters=base_filters * 2, stride=1)

    # Stage 3 — 2 blocks, downsample
    x = residual_block(x, filters=base_filters * 4, stride=2)
    x = residual_block(x, filters=base_filters * 4, stride=1)

    # Stage 4 — 2 blocks, downsample, SE attention
    x = residual_block(x, filters=base_filters * 8, stride=2)
    x = residual_block(x, filters=base_filters * 8, stride=1)
    x = se_block(x, reduction=4)                               # ← NEW

    # Stage 5 — 1 block, downsample, SE attention
    x = residual_block(x, filters=base_filters * 16, stride=2)
    x = se_block(x, reduction=4)                               # ← NEW

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

    return keras.Model(inputs, outputs, name="ResNet_SE")


def build_efficientnet(
    input_shape=(64, 64, 3),
    num_classes=200,
    pretrained=False,
    dropout_rate=0.3,
):
    """Build EfficientNetV2B0 with its built-in raw-pixel preprocessing."""
    inputs = keras.Input(shape=input_shape)
    x = layers.Activation("linear", dtype="float32", name="input_float32_cast")(inputs)

    weights_config = "imagenet" if pretrained else None
    backbone = keras.applications.EfficientNetV2B0(
        include_top=False,
        weights=weights_config,
        input_shape=input_shape,
    )

    x = backbone(x)

    # Classification head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

    return keras.Model(inputs, outputs, name="Tiny_EfficientNetV2")


def build_convnext(
    input_shape=(64, 64, 3),
    num_classes=200,
    pretrained=False,
    dropout_rate=0.3,
):
    """Build ConvNeXtTiny with its built-in raw-pixel preprocessing."""
    inputs = keras.Input(shape=input_shape)
    x = layers.Activation("linear", dtype="float32", name="input_float32_cast")(inputs)

    weights_config = "imagenet" if pretrained else None
    backbone = keras.applications.ConvNeXtTiny(
        include_top=False,
        weights=weights_config,
        input_shape=input_shape,
    )

    x = backbone(x)

    x = layers.GlobalAveragePooling2D()(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

    return keras.Model(inputs, outputs, name="Tiny_ConvNeXt")


def build_vit(
    input_shape=(64, 64, 3),
    num_classes=200,
    patch_size=8,
    projection_dim=64,
    num_heads=8,
    transformer_layers=6,
    dropout_rate=0.3,
    layer_scale_init=None,
):
    """Build the pre-norm ViT with a class token and stochastic depth."""
    from keras.src.applications.convnext import LayerScale

    num_patches = (input_shape[0] // patch_size) * (input_shape[1] // patch_size)
    key_dim = max(1, projection_dim // num_heads)

    inputs = keras.Input(shape=input_shape)
    x = layers.Activation("linear", dtype="float32", name="input_float32_cast")(inputs)

    patches         = Patches(patch_size)(x)
    encoded_patches = PatchEncoder(num_patches, projection_dim)(patches)

    if transformer_layers > 1:
        depth_rates = [
            dropout_rate * i / (transformer_layers - 1)
            for i in range(transformer_layers)
        ]
    else:
        depth_rates = [0.0]

    for layer_idx in range(transformer_layers):
        x1 = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
        attention_output = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=key_dim, dropout=dropout_rate,
        )(x1, x1)

        if layer_scale_init is not None:
            attention_output = LayerScale(layer_scale_init, projection_dim)(attention_output)
        sd_rate = depth_rates[layer_idx]
        if sd_rate > 0.0:
            attention_output = layers.Dropout(
                rate=sd_rate, noise_shape=(None, 1, 1),
            )(attention_output)

        x2 = layers.Add()([attention_output, encoded_patches])
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        x3 = layers.Dense(projection_dim * 4, activation="gelu")(x3)
        x3 = layers.Dropout(dropout_rate)(x3)
        x3 = layers.Dense(projection_dim)(x3)
        if layer_scale_init is not None:
            x3 = LayerScale(layer_scale_init, projection_dim)(x3)

        if sd_rate > 0.0:
            x3 = layers.Dropout(
                rate=sd_rate, noise_shape=(None, 1, 1),
            )(x3)

        encoded_patches = layers.Add()([x3, x2])

    representation = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
    cls_output     = representation[:, 0, :]
    cls_output     = layers.Dropout(dropout_rate)(cls_output)
    outputs        = layers.Dense(num_classes, activation="softmax", dtype="float32")(cls_output)

    return keras.Model(inputs=inputs, outputs=outputs, name="Tiny_ViT_v3")


# ===========================================================================
# SECTION 3 — TRANSFER LEARNING HELPER
# ===========================================================================


def set_backbone_trainable(model, trainable, num_layers_to_unfreeze=200, *, freeze_batch_norm=False):
    """
    Freeze or partially unfreeze the backbone of a pretrained model.

    Parameters
    ----------
    model : keras.Model
    trainable : bool
        False = Phase 1 (freeze all).
        True  = Phase 2 (unfreeze last N layers).
    num_layers_to_unfreeze : int
        Use 9999 to unfreeze the entire backbone.
    """
    backbone = get_backbone(model)
    if backbone is None:
        raise ValueError(f"{model.name} has no transfer-learning backbone.")

    if not trainable:
        backbone.trainable = False
        print(
            f"🔒 Backbone FROZEN ({len(backbone.layers)} layers). "
            "Head-only training."
        )
    else:
        backbone.trainable = True
        for layer in backbone.layers:
            layer.trainable = False

        n = min(num_layers_to_unfreeze, len(backbone.layers))
        for layer in backbone.layers[len(backbone.layers) - n:]:
            layer.trainable = not (freeze_batch_norm and isinstance(layer, layers.BatchNormalization))

        n_trainable = sum(1 for la in backbone.layers if la.trainable)
        n_frozen    = len(backbone.layers) - n_trainable
        print(
            f"🔓 Backbone PARTIALLY UNFROZEN — "
            f"{n_trainable} layers trainable, {n_frozen} frozen."
        )


# ===========================================================================
# SECTION 4 — MODEL FACTORY
# ===========================================================================


def get_model(
    model_name,
    input_shape=(64, 64, 3),
    num_classes=200,
    pretrained=False,
    **kwargs,
):
    """Factory — instantiate any model by name."""
    if model_name == "resnet":
        return build_baseline_resnet(input_shape, num_classes, **kwargs)
    elif model_name == "efficientnet":
        return build_efficientnet(input_shape, num_classes, pretrained, **kwargs)
    elif model_name == "convnext":
        return build_convnext(input_shape, num_classes, pretrained, **kwargs)
    elif model_name == "vit":
        return build_vit(input_shape, num_classes, **kwargs)
    else:
        raise ValueError(
            f"Unknown model_name='{model_name}'. "
            "Choose from: 'resnet', 'efficientnet', 'convnext', 'vit'."
        )


def get_backbone(model):
    """Find the nested application backbone in current and historical models."""
    return next(
        (layer for layer in model.layers if isinstance(layer, keras.Model)
         and layer.name.startswith(("efficientnet", "convnext"))),
        None,
    )


def get_model_type(model):
    backbone = get_backbone(model)
    if backbone is not None:
        return "efficientnet" if backbone.name.startswith("efficientnet") else "convnext"
    if any(isinstance(layer, Patches) for layer in model.layers):
        return "vit"
    if "resnet" in model.name.lower():
        return "resnet"
    raise ValueError(f"Unrecognized Tiny ImageNet architecture: {model.name}.")


def get_input_size(model):
    _, height, width, channels = model.input_shape
    if height is None or height != width or channels != 3:
        raise ValueError(f"Expected one square RGB model input, found {model.input_shape}.")
    return height


def _cast_float32(images):
    return tf.cast(images, tf.float32)


class _LegacyInputCast(layers.Lambda):
    @classmethod
    def from_config(cls, config):
        # The old EfficientNet, ConvNeXt and ViT used a Lambda for this cast.
        # Reconstruct that operation without deserializing Python bytecode.
        if (config.get("module") != "src.models"
                or config.get("name") not in ("lambda", "input_float32_cast")
                or config.get("function_type") != "lambda"
                or config.get("arguments")
                or config.get("output_shape") is not None):
            raise ValueError("Unrecognized legacy Lambda layer.")
        return layers.Lambda(_cast_float32, **{
            key: config[key] for key in ("name", "trainable", "dtype") if key in config
        })


def load_checkpoint(path):
    """Load current models and the original Keras 2 archives in safe mode."""
    from keras.src.applications.convnext import LayerScale, StochasticDepth
    from keras.src.saving.serialization_lib import ObjectSharingScope

    custom_objects = {
        "Patches": Patches,
        "PatchEncoder": PatchEncoder,
        "LayerScale": LayerScale,
        "StochasticDepth": StochasticDepth,
    }
    try:
        with ZipFile(path) as archive:
            config = json.loads(archive.read("config.json"))
    except (BadZipFile, KeyError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid Keras checkpoint {path}.") from error
    casts = [layer for layer in config["config"].get("layers", [])
             if layer.get("class_name") == "Lambda" and layer["config"].get("module") == "src.models"]
    if not casts:
        return keras.models.load_model(path, compile=False, safe_mode=True, custom_objects=custom_objects)

    # Keras 2 archives store built-in Lambda with no registered name, so the
    # custom-object override needs to be applied to these specific configs.
    custom_objects["TinyImageNetLegacyCast"] = _LegacyInputCast
    for layer in casts:
        layer["registered_name"] = "TinyImageNetLegacyCast"
    config.pop("compile_config", None)
    with ObjectSharingScope():
        model = keras.saving.deserialize_keras_object(config, custom_objects=custom_objects, safe_mode=True)
    model.load_weights(path)
    return model
