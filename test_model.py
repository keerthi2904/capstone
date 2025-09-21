import tensorflow as tf
import numpy as np
import cv2
from pathlib import Path
from config import Config

class ModelPredictor:
    def __init__(self, model_path, config):
        self.config = config
        self.model = tf.keras.models.load_model(model_path)
        self.class_names = ['Benign', 'Malignant']
    
    def preprocess_image(self, image_path):
        """Preprocess single image for prediction"""
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, self.config.IMAGE_SIZE)
        
        image = image.astype('float32') / 255.0
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def predict(self, image_path):
        """Make prediction on single image"""
        image = self.preprocess_image(image_path)
        
        predictions = self.model.predict(image, verbose=0)
        
        probability = float(np.max(predictions))
        predicted_class = int(np.argmax(predictions))
        class_name = self.class_names[predicted_class]
        
        return {
            'class': class_name,
            'probability': probability,
            'benign_prob': float(predictions[0][0]),
            'malignant_prob': float(predictions[0][1])
        }
    
    def predict_batch(self, image_paths):
        """Make predictions on multiple images"""
        results = []
        for img_path in image_paths:
            try:
                result = self.predict(img_path)
                result['image_path'] = str(img_path)
                results.append(result)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        
        return results

def test_trained_model():
    """Test the trained model on new images"""
    config = Config()
    model_path = config.MODELS_DIR / 'best_hybrid_model.h5'
    
    if not model_path.exists():
        print(f"Model not found at {model_path}")
        print("Please train the model first using main.py")
        return
    
    predictor = ModelPredictor(model_path, config)
    
    # Test on a single image (update path)
    test_image_path = "path/to/your/test/image.jpg"
    
    if Path(test_image_path).exists():
        result = predictor.predict(test_image_path)
        
        print(f"Image: {test_image_path}")
        print(f"Prediction: {result['class']}")
        print(f"Confidence: {result['probability']:.4f}")
        print(f"Benign probability: {result['benign_prob']:.4f}")
        print(f"Malignant probability: {result['malignant_prob']:.4f}")
    else:
        print(f"Test image not found: {test_image_path}")

if __name__ == "__main__":
    test_trained_model()