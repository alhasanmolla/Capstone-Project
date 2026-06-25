# data_ingestion.py
import os
import logging
import yaml
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.logger import logging  # আপনার কাস্টম লগার
# from src.connections import s3_connection  # আপনার S3 কানেকশন মডিউল

# pandas ফিউচার ওয়ার্নিং ডাউনকাস্টিং কনফিগারেশন
pd.set_option('future.no_silent_downcasting', True)


class DataIngestionConfig:
    """প্রজেক্টের যাবতীয় পাথ এবং কনফিগারেশন ডিফাইন করার ক্লাস।"""
    def __init__(self, params_path: str = 'params.yaml'):
        self.params_path = params_path
        self.raw_data_dir = os.path.join('./data', 'raw')
        self.train_data_path = os.path.join(self.raw_data_dir, "train.parquet")
        self.test_data_path = os.path.join(self.raw_data_dir, "test.parquet")


class DataIngestion:
    """ডেটা লোড, প্রিপ্রসেস, স্প্লিট এবং সেভ করার মূল মডিউল ক্লাস।"""
    def __init__(self, config: DataIngestionConfig):
        self.config = config
        self.params = self._load_params()

    def _load_params(self) -> dict:
        """YAML ফাইল থেকে প্যারামিটার লোড করার প্রাইভেট মেথড।"""
        try:
            with open(self.config.params_path, 'r') as file:
                params = yaml.safe_load(file)
            logging.debug('Parameters retrieved from %s', self.config.params_path)
            return params
        except FileNotFoundError:
            logging.error('File not found: %s', self.config.params_path)
            raise
        except yaml.YAMLError as e:
            logging.error('YAML error: %s', e)
            raise
        except Exception as e:
            logging.error('Unexpected error while loading params: %s', e)
            raise

    def load_data(self, data_url: str) -> pd.DataFrame:
        """নির্দিষ্ট URL বা সোর্স থেকে CSV ডেটা লোড করার মেথড।"""
        try:
            df = pd.read_csv(data_url)
            logging.info('Data successfully loaded from %s', data_url)
            return df
        except pd.errors.ParserError as e:
            logging.error('Failed to parse the CSV file: %s', e)
            raise
        except Exception as e:
            logging.error('Unexpected error occurred while loading the data: %s', e)
            raise

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """ডেটা ক্লিনিং এবং প্রিপ্রসেসিং করার মেথড।"""
        try:
            logging.info("Starting data pre-processing...")
            # শুধুমাত্র পজিটিভ এবং নেগেটিভ সেন্টিমেন্ট ফিল্টার করা
            final_df = df[df['sentiment'].isin(['positive', 'negative'])].copy()
            # লেবেল এনকোডিং (positive -> 1, negative -> 0)
            final_df['sentiment'] = final_df['sentiment'].replace({'positive': 1, 'negative': 0})
            logging.info('Data preprocessing completed successfully')
            return final_df
        except KeyError as e:
            logging.error('Missing required column in the dataframe: %s', e)
            raise
        except Exception as e:
            logging.error('Unexpected error during preprocessing: %s', e)
            raise

    def save_train_test_data(self, train_data: pd.DataFrame, test_data: pd.DataFrame) -> None:
        """ট্রেন এবং টেস্ট ডেটাসেট লোকাল ডিরেক্টরিতে সেভ করার মেথড।"""
        try:
            os.makedirs(self.config.raw_data_dir, exist_ok=True)
            train_data.to_parquet(self.config.train_data_path, index=False)
            test_data.to_parquet(self.config.test_data_path, index=False)
            logging.debug('Train and test data saved to %s', self.config.raw_data_dir)
        except Exception as e:
            logging.error('Unexpected error occurred while saving the data: %s', e)
            raise

    def initiate_data_ingestion(self, data_url: str) -> tuple:
        """পুরো ইনজেশন পাইপলাইনকে এক জায়গা থেকে ট্রিগার করার মেইন মেথড।"""
        try:
            logging.info("Data Ingestion pipeline started.")
            
            # ১. প্যারামিটার থেকে টেস্ট সাইজ নেওয়া
            test_size = self.params['data_ingestion']['test_size']
            
            # ২. ডেটা লোড করা
            df = self.load_data(data_url)
            
            # ৩. ডেটা প্রিপ্রসেস করা
            final_df = self.preprocess_data(df)
            
            # ৪. ট্রেন-টেস্ট স্প্লিট করা
            train_data, test_data = train_test_split(
                final_df, test_size=test_size, random_state=42
            )
            
            # ৫. ডেটা সেভ করা
            self.save_train_test_data(train_data, test_data)
            
            logging.info("Data Ingestion pipeline completed successfully.")

            # ফাইল দুটির সঠিক ঠিকানা (Path)
            # self.config.train_data_path মানে হলো: './data/raw/train.parquet'
            # self.config.test_data_path মানে হলো: './data/raw/test.parquet'
            return self.config.train_data_path, self.config.test_data_path 

        except Exception as e:
            logging.error('Failed to complete the data ingestion process: %s', e)
            raise


if __name__ == '__main__':
    try:
        # কনফিগারেশন এবং ইনজেশন অবজেক্ট তৈরি
        config = DataIngestionConfig(params_path='params.yaml')
        data_ingestion = DataIngestion(config=config)
        
        # পাইপলাইন রান করা
        DATA_URL = 'https://raw.githubusercontent.com/vikashishere/Datasets/refs/heads/main/data.csv'
        train_path, test_path = data_ingestion.initiate_data_ingestion(data_url=DATA_URL)
        
        print(f"Pipeline executed successfully! Data saved to: {config.raw_data_dir}")
        
    except Exception as e:
        print(f"Execution Error: {e}")
