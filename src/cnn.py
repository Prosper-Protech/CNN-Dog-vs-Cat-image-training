"""
Convolutional Neural Network Architecture Builder.
Supports custom modular CNN and Transfer Learning backbones (e.g., MobileNetV2).
"""

from typing import Tuple, Optional
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses, metrics

from config import config
from src.logger import get_logger

logger = get_logger("CNN Architecture")


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    learning_rate: float = config.LEARNING_RATE
) -> tf.keras.Model:
    """
    Builds and compiles the default 3-block Convolutional Neural Network.

    Architecture:
        - Input Layer: (150, 150, 3)
        - Conv2D (32, 3x3, activation='relu', padding='same')
        - MaxPooling2D (2x2)
        - Conv2D (64, 3x3, activation='relu', padding='same')
        - MaxPooling2D (2x2)
        - Conv2D (128, 3x3, activation='relu', padding='same')
        - MaxPooling2D (2x2)
        - Flatten
        - Dense (512, activation='relu')
        - Dropout (0.5)
        - Dense (1, activation='sigmoid')

    Args:
        input_shape (Tuple[int, int, int]): Shape of input image tensor.
        learning_rate (float): Initial learning rate for Adam optimizer.

    Returns:
        tf.keras.Model: Compiled Keras Sequential Model.
    """
    logger.info(f"Building Custom CNN Model with input shape {input_shape}...")

    model = models.Sequential(
        [
            layers.Input(shape=input_shape, name="input_layer"),
            
            # Conv Block 1
            layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv1"),
            layers.BatchNormalization(name="bn1"),
            layers.MaxPooling2D((2, 2), name="pool1"),
            
            # Conv Block 2
            layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2"),
            layers.BatchNormalization(name="bn2"),
            layers.MaxPooling2D((2, 2), name="pool2"),
            
            # Conv Block 3
            layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv3"),
            layers.BatchNormalization(name="bn3"),
            layers.MaxPooling2D((2, 2), name="pool3"),
            
            # Conv Block 4 (Optional Deep Block)
            layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv4"),
            layers.BatchNormalization(name="bn4"),
            layers.MaxPooling2D((2, 2), name="pool4"),
            
            # Classification Dense Head
            layers.Flatten(name="flatten"),
            layers.Dense(512, activation="relu", name="dense_512"),
            layers.Dropout(0.5, name="dropout"),
            layers.Dense(1, activation="sigmoid", name="output_layer"),
        ],
        name="DogCat_Custom_CNN"
    )

    optimizer = optimizers.Adam(learning_rate=learning_rate)
    loss_fn = losses.BinaryCrossentropy()
    
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[metrics.BinaryAccuracy(name="accuracy"), metrics.Precision(name="precision"), metrics.Recall(name="recall")]
    )

    logger.info("Custom CNN compiled successfully.")
    return model


def build_transfer_learning_model(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    learning_rate: float = config.LEARNING_RATE
) -> tf.keras.Model:
    """
    Builds and compiles a Transfer Learning model using pre-trained MobileNetV2 backbone.

    Args:
        input_shape (Tuple[int, int, int]): Shape of input image tensor.
        learning_rate (float): Learning rate for fine-tuning.

    Returns:
        tf.keras.Model: Compiled Transfer Learning model.
    """
    logger.info("Building Transfer Learning model with MobileNetV2 backbone...")

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False  # Freeze pre-trained weights initially

    inputs = layers.Input(shape=input_shape, name="input_layer")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dense(256, activation="relu", name="dense_256")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output_layer")(x)

    model = models.Model(inputs, outputs, name="DogCat_MobileNetV2")

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss=losses.BinaryCrossentropy(),
        metrics=[metrics.BinaryAccuracy(name="accuracy"), metrics.Precision(name="precision"), metrics.Recall(name="recall")]
    )

    logger.info("Transfer Learning MobileNetV2 compiled successfully.")
    return model
