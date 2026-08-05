# model_handler.py
import os
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import warnings
warnings.filterwarnings('ignore')

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, 'static')

class EdemaDetector:
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.input_size = (224, 224)
        self.load_model()
    
    def load_model(self):
        try:
            print(f"Loading model from: {self.model_path}")
            self.model = load_model(self.model_path)
            print("Model loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def preprocess_image(self, img_path):
        img = image.load_img(img_path, target_size=self.input_size)
        img_array = image.img_to_array(img)
        img_array = img_array / 255.0
        img_batch = np.expand_dims(img_array, axis=0)
        return img_batch, img
    
    def predict(self, img_path):
        try:
            img_batch, original_img = self.preprocess_image(img_path)
            prediction = self.model.predict(img_batch, verbose=0)[0][0]
            
            if prediction > 0.5:
                diagnosis = "PULMONARY EDEMA"
                confidence = prediction * 100
                risk_level = "HIGH"
                message = "Fluid accumulation detected in lung tissue."
            else:
                diagnosis = "NORMAL"
                confidence = (1 - prediction) * 100
                risk_level = "LOW"
                message = "No significant abnormalities detected."
            
            heatmap_path = self.generate_heatmap(img_path, prediction)
            
            return {
                'success': True,
                'diagnosis': diagnosis,
                'confidence': round(confidence, 1),
                'raw_score': round(float(prediction), 4),
                'risk_level': risk_level,
                'message': message,
                'heatmap_path': heatmap_path
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def generate_heatmap(self, img_path, prediction):
        try:
            original = cv2.imread(img_path)
            original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
            original = cv2.resize(original, (224, 224))
            gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            magnitude = np.sqrt(sobelx**2 + sobely**2)
            magnitude = magnitude / magnitude.max()
            heatmap = cv2.applyColorMap(np.uint8(255 * magnitude), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)
            
            output_path = os.path.join(STATIC_DIR, 'results', 'heatmap_latest.png')
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            return '/static/results/heatmap_latest.png'
        except Exception as e:
            print(f"Heatmap error: {e}")
            return None

_detector = None

def get_detector():
    global _detector
    if _detector is None:
        model_path = os.path.join(os.path.dirname(__file__), 'edema_model.h5')
        if not os.path.exists(model_path):
            model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'edema_model.h5')
        print(f"Loading model from: {model_path}")
        _detector = EdemaDetector(model_path)
    return _detector