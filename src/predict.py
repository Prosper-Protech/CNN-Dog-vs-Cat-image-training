"""
Prediction and Inference Pipeline using MobileNetV2 for ImageNet Classification.
"""

import argparse
from pathlib import Path
from typing import Dict, Any, Union, List, Optional
import numpy as np
import tensorflow as tf
from PIL import Image

from config import config
from src.logger import get_logger
from src.utils import is_valid_image

logger = get_logger("Predictor")


class DogCatPredictor:
    """
    Inference wrapper class that handles ImageNet pre-trained model loading and prediction.
    """

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model: Optional[tf.keras.Model] = None
        self._load_model()

    def _load_model(self) -> None:
        """Loads MobileNetV2 model into memory."""
        logger.info("Loading pre-trained MobileNetV2 (ImageNet) model...")
        self.model = tf.keras.applications.MobileNetV2(weights='imagenet', include_top=True)
        logger.info("MobileNetV2 loaded successfully.")

    def predict_single(self, image_input: Union[str, Path, Image.Image, np.ndarray]) -> Dict[str, Any]:
        """
        Predicts class for a single image.

        Args:
            image_input (Union[str, Path, Image.Image, np.ndarray]): Image file path, PIL Image, or array.

        Returns:
            Dict[str, Any]: Dictionary containing 'prediction', 'confidence', and 'raw_probability'.
        """
        if self.model is None:
            self._load_model()

        # MobileNetV2 expects 224x224 images and its own preprocessing
        if isinstance(image_input, (str, Path)):
            img = tf.keras.utils.load_img(str(image_input), target_size=(224, 224))
        elif isinstance(image_input, Image.Image):
            img = image_input.resize((224, 224))
        else:
            img = tf.keras.utils.array_to_img(image_input).resize((224, 224))
            
        img_array = tf.keras.utils.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

        preds = self.model.predict(img_array, verbose=0)
        
        # Decode top 3 predictions
        decoded_top3 = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=3)[0]
        
        # Get the primary prediction details
        class_id_str, class_name, prob = decoded_top3[0]
        raw_prob = float(prob)
        
        # Format top 3
        top_predictions = []
        for _, name, p in decoded_top3:
            name_fmt = " ".join([word.capitalize() for word in name.replace("_", " ").split()])
            top_predictions.append({
                "label": name_fmt,
                "confidence": float(p) * 100.0
            })
            
        # Extract dimensions
        if isinstance(img, Image.Image):
            dimensions = f"{img.width}x{img.height}"
        else:
            dimensions = "224x224"
        
        # Find the argmax index (0-999) to check category
        idx = int(np.argmax(preds[0]))
        
        if 151 <= idx <= 268:
            category = "Dog"
        elif 281 <= idx <= 285:
            category = "Cat"
        else:
            category = "Not a Pet"

        # Format label to look like "Dog (golden retriever)"
        # Capitalize words in class_name
        class_name_formatted = " ".join([word.capitalize() for word in class_name.replace("_", " ").split()])
        formatted_label = f"{category} ({class_name_formatted})"
        confidence = raw_prob * 100.0

        logger.info(f"Prediction: {formatted_label} | Confidence: {confidence:.2f}% | Raw Prob: {raw_prob:.4f}")
        return {
            "prediction": formatted_label,
            "confidence": confidence,
            "raw_probability": raw_prob,
            "base_category": category,
            "top_predictions": top_predictions,
            "dimensions": dimensions
        }

    def predict_batch(self, image_inputs: List[Union[str, Path, Image.Image]]) -> List[Dict[str, Any]]:
        """
        Predicts classes for a list of images.

        Args:
            image_inputs (List[Union[str, Path, Image.Image]]): List of image inputs.

        Returns:
            List[Dict[str, Any]]: List of prediction result dictionaries.
        """
        results = []
        for img in image_inputs:
            try:
                res = self.predict_single(img)
                results.append(res)
            except Exception as e:
                logger.error(f"Failed to predict image {img}: {e}")
                results.append({
                    "prediction": "Error",
                    "confidence": 0.0,
                    "raw_probability": 0.0,
                    "base_category": "Error",
                    "error": str(e)
                })
        return results


def predict_cli(image_path: str, model_path: Optional[str] = None) -> None:
    """CLI handler for predicting single image."""
    predictor = DogCatPredictor(model_path=model_path)
    res = predictor.predict_single(image_path)
    
    print("\n" + "=" * 40)
    print("      DOG vs CAT PREDICTION RESULT")
    print("=" * 40)
    print(f"Prediction:   {res['prediction']}")
    print(f"Category:     {res['base_category']}")
    print(f"Confidence:   {res['confidence']:.2f}%")
    print(f"Probability:  {res['raw_probability']:.4f}")
    print("=" * 40 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Dog vs Cat from image file")
    parser.add_argument("--image", type=str, required=True, help="Path to input image file")
    parser.add_argument("--model", type=str, default=None, help="Path to trained .keras model file")
    
    args = parser.parse_args()
    predict_cli(args.image, args.model)
