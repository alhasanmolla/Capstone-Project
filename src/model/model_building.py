import numpy as np
import pandas as pd
import pickle
from sklearn.naive_bayes import MultinomialNB
import yaml
from src.logger import logging
import os


class ModelBuildingConfig:
    def __init__(self) -> None:
        # read data from data/processed/train_features.parquet and data/processed/test_features.parquet 
        self.processed_data_dir = os.path.join("./data","processed")
        self.processed_train_path = os.path.join(self.processed_data_dir, "train_features.parquet")
        self.processed_test_path = os.path.join(self.processed_data_dir, "test_features.parquet")

        # models directory
        self.models_dir = os.path.join("./models")
        self.model_path = os.path.join(self.models_dir, "model.pkl")

        # target column
        self.target_column = 'label'



class ModelBuilding:
    def __init__(self, config: ModelBuildingConfig):
        self.config = config
    
    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load data from a CSV file."""
        try:
            df = pd.read_csv(file_path)
            logging.info('Data loaded from %s', file_path)
            return df
        except pd.errors.ParserError as e:
            logging.error('Failed to parse the CSV file: %s', e)
            raise
        except Exception as e:
            logging.error('Unexpected error occurred while loading the data: %s', e)
            raise

    def train_model(self, X_train: np.ndarray, y_train: np.ndarray) -> MultinomialNB:
        """Train the Multinomial Naive Bayes model."""
        try:    
            clf = MultinomialNB(alpha=1.0)
            clf.fit(X_train, y_train)
            logging.info('Model training completed')
            return clf
        except Exception as e:
            logging.error('Error during model training: %s', e)
            raise

    def save_model(self, model, file_path: str) -> None:
        """Save the trained model to a file."""
        try:
            with open(file_path, 'wb') as file:
                pickle.dump(model, file)
            logging.info('Model saved to %s', file_path)
        except Exception as e:
            logging.error('Error occurred while saving the model: %s', e)
            raise

    def initiate_model_building(self) -> None:
        """Initiate the model building process."""
        try:
            # Load processed data
            train_data = self.load_data(self.config.processed_train_path)

            # Prepare training data
            X_train = train_data.drop(columns=[self.config.target_column]).values
            y_train = train_data[self.config.target_column].values

            # Train the model
            model = self.train_model(X_train, y_train)

            # Save the trained model
            self.save_model(model, self.config.model_path)

            logging.info('Model building completed successfully')
        except Exception as e:
            logging.error('Error occurred during model building: %s', e)
            raise


if __name__ == "__main__":
    try:
        # Initialize paths
        model_building_config = ModelBuildingConfig()

        # Initialize the model building class
        model_builder = ModelBuilding(model_building_config)

        # Initiate model building
        model_builder.initiate_model_building()

        logging.info('Model building completed successfully')
    except Exception as e:
        logging.error('Error occurred during model building: %s', e)
        raise