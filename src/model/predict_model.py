import os
import sys
# Ensure the script can find the 'src' module within the Capstone-Project
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

import pickle
import pandas as pd
from src.logger import logging
from src.data.data_preprocessing import DataTransformation, DataTransformationConfig

class PredictionPipeline:
    def __init__(self):
        self.model_path = os.path.join("models", "model.pkl")
        self.vectorizer_path = os.path.join("models", "vectorizer.pkl")
        
        # Initialize the text preprocessor
        self.config = DataTransformationConfig()
        self.preprocessor = DataTransformation(self.config)

    def load_object(self, file_path):
        """Helper to load a pickle object."""
        try:
            with open(file_path, "rb") as file_obj:
                return pickle.load(file_obj)
        except Exception as e:
            logging.error(f"Error loading object from {file_path}: {e}")
            raise e

    def predict(self, text: str) -> str:
        """Process the input text and return the sentiment prediction."""
        try:
            logging.info("Starting prediction pipeline.")
            
            # 1. Clean the input text
            clean_text = self.preprocessor._clean_text(text)
            logging.info(f"Cleaned text: {clean_text}")
            
            # 2. Load the vectorizer and transform the text
            vectorizer = self.load_object(self.vectorizer_path)
            vectorized_text = vectorizer.transform([clean_text])
            
            # 3. Load the model and predict
            model = self.load_object(self.model_path)
            prediction = model.predict(vectorized_text)[0]
            
            # 4. Map the prediction to a human-readable label
            # (Handling both cases: if the model outputs 1/0 or 'positive'/'negative')
            if prediction == 1 or str(prediction).lower() == 'positive':
                result = "Positive"
            else:
                result = "Negative"
                
            logging.info(f"Prediction successful: {result}")
            return result
            
        except Exception as e:
            logging.error(f"Error occurred during prediction: {e}")
            raise e

if __name__ == '__main__':
    pipeline = PredictionPipeline()
    
    # Let's test with a sample positive review
    sample_text_1 = "This movie is absolutely wonderful, a masterpiece! I loved every minute of it."
    result_1 = pipeline.predict(sample_text_1)
    print(f"Review: {sample_text_1}\nPrediction: {result_1}\n")
    
    # Let's test with a sample negative review
    sample_text_2 = "Terrible movie. The plot was boring and the acting was incredibly bad."
    result_2 = pipeline.predict(sample_text_2)
    print(f"Review: {sample_text_2}\nPrediction: {result_2}\n")
