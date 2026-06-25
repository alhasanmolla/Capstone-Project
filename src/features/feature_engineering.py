# feature engineering
import numpy as np
import pandas as pd
import os
from sklearn.feature_extraction.text import CountVectorizer
import yaml
from src.logger import logging
import pickle



class DataFeatureEngineeringConfig:
    def __init__(self):
        # read data from interim data
        self.interim_data_dir = os.path.join("./data", "interim")
        self.transformed_train_path = os.path.join(self.interim_data_dir, "train_processed.parquet")
        self.transformed_test_path = os.path.join(self.interim_data_dir, "test_processed.parquet")

        # save processed data
        self.processed_data_dir = os.path.join("./data","processed")
        self.processed_train_path = os.path.join(self.processed_data_dir, "train_features.parquet")
        self.processed_test_path = os.path.join(self.processed_data_dir, "test_features.parquet")


        self.vectorizer_path = os.path.join("./models", "vectorizer.pkl")

        self.target_column = 'review'
        self.max_features = 50




class DataFeatureEngineering:
    def __init__(self, config: DataFeatureEngineeringConfig):
        self.config = config
        self.vectorizer = CountVectorizer(max_features=self.config.max_features)

    def load_data(self, data_path: str) -> pd.DataFrame:
        """Load parameters from a YAML file."""
        try:
            with open(params_path, 'r') as file:
                params = yaml.safe_load(file)
            logging.debug('Parameters retrieved from %s', params_path)
            return params
        except FileNotFoundError:
            logging.error('File not found: %s', params_path)
            raise
        except yaml.YAMLError as e:
            logging.error('YAML error: %s', e)
            raise
        except Exception as e:
            logging.error('Unexpected error: %s', e)
            raise


    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load data from a CSV file."""
        try:
            df = pd.read_parquet(file_path)
            df.fillna('', inplace=True)
            logging.info('Data loaded and NaNs filled from %s', file_path)
            return df
        except pd.errors.ParserError as e:
            logging.error('Failed to parse the CSV file: %s', e)
            raise
        except Exception as e:
            logging.error('Unexpected error occurred while loading the data: %s', e)
            raise



    def apply_bow(self, train_data: pd.DataFrame, test_data: pd.DataFrame) -> tuple:
        """Apply Count Vectorizer to the data."""
        try:
            logging.info("Applying BOW...")
            vectorizer = CountVectorizer(max_features=self.config.max_features)
                
            X_train = train_data[self.config.target_column].values
            y_train = train_data['sentiment'].values
            X_test = test_data[self.config.target_column].values
            y_test = test_data['sentiment'].values

            X_train_bow = vectorizer.fit_transform(X_train)
            X_test_bow = vectorizer.transform(X_test)

            train_df = pd.DataFrame(X_train_bow.toarray())
            train_df['label'] = y_train

            test_df = pd.DataFrame(X_test_bow.toarray())
            test_df['label'] = y_test

            # save vectorizer
            with open(self.config.vectorizer_path, 'wb') as f:
                pickle.dump(vectorizer, f)
            logging.info('Bag of Words applied and data transformed')

            return train_df, test_df
        except Exception as e:
            logging.error('Error during Bag of Words transformation: %s', e)
            raise



    def save_data(self, df: pd.DataFrame, file_path: str) -> None:
        """Save the dataframe to a CSV file."""
        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            df.to_csv(file_path, index=False)
            logging.info('Data saved to %s', file_path)
        except Exception as e:
            logging.error('Unexpected error occurred while saving the data: %s', e)
            raise



    def initiate_data_feature_engineering(self) -> tuple:
        """Initiate the data feature engineering process."""
        try:
            logging.info("Initiating data feature engineering...")
            train_data = self.load_data(self.config.transformed_train_path)
            test_data = self.load_data(self.config.transformed_test_path)
            train_df, test_df = self.apply_bow(train_data, test_data)
            self.save_data(train_df, self.config.processed_train_path)
            self.save_data(test_df, self.config.processed_test_path)
            logging.info("Data feature engineering completed successfully.")
            return self.config.processed_train_path, self.config.processed_test_path
        except Exception as e:
            logging.error('Error during data feature engineering: %s', e)
            raise




if __name__ == "__main__":
    config = DataFeatureEngineeringConfig()
    feature_engineering = DataFeatureEngineering(config)
    feature_engineering.initiate_data_feature_engineering()