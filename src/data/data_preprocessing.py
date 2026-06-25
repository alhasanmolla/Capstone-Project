# data_transformation.py
import os
import re
import string
import logging
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from src.logger import logging  # আপনার কাস্টম লগার

# প্রয়োজনীয় NLTK ডাটাবেজ ডাউনলোড (যদি আগে থেকে না থাকে)
nltk.download('wordnet', quiet=True)
nltk.download('stopwords', quiet=True)


class DataTransformationConfig:
    """ডাটা ট্রান্সফরমেশন মডিউলের ইনপুট ও আউটপুট পাথ কনফিগারেশন ক্লাস।"""
    def __init__(self):
        # ইনপুট পাথ (Data Ingestion থেকে আসা ডাটা)
        self.raw_data_dir = os.path.join('./data', 'raw')
        self.train_data_path = os.path.join(self.raw_data_dir, "train.parquet")
        self.test_data_path = os.path.join(self.raw_data_dir, "test.parquet")
        
        # আউটপুট পাথ (প্রসেসড ডাটা সেভ করার জায়গা)
        self.interim_data_dir = os.path.join("./data", "interim")
        self.transformed_train_path = os.path.join(self.interim_data_dir, "train_processed.parquet")
        self.transformed_test_path = os.path.join(self.interim_data_dir, "test_processed.parquet")


class DataTransformation:
    """টেক্সট ডাটা ক্লিনিং, লেমাটাইজেশন এবং প্রসেসিং করার মূল মডিউল ক্লাস।"""
    def __init__(self, config: DataTransformationConfig):
        self.config = config
        # লেমাটাইজার এবং স্টপওয়ার্ডস একবারই মেমোরিতে লোড করে রাখা (Performance Optimization)
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

    def _clean_text(self, text: str) -> str:
        """একটি একক টেক্সট স্ট্রিংকে ক্লিন করার প্রাইভেট হেল্পার মেথড।"""
        if not isinstance(text, str):
            return ""
            
        # ১. URL রিমুভ করা
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        # ২. সংখ্যা বা ডিজিট রিমুভ করা
        text = ''.join([char for char in text if not char.isdigit()])
        # ৩. লোয়ারকেস (Lowercase) করা
        text = text.lower()
        # ৪. পাঙ্কচুয়েশন বা বিরামচিহ্ন রিমুভ করা
        text = re.sub('[%s]' % re.escape(string.punctuation), ' ', text)
        text = text.replace('؛', "")
        # ৫. অতিরিক্ত হোয়াইট স্পেস রিমুভ করা
        text = re.sub('\s+', ' ', text).strip()
        # ৬. স্টপ ওয়ার্ডস বাদ দেওয়া
        text = " ".join([word for word in text.split() if word not in self.stop_words])
        # ৭. লেমাটাইজেশন (Lemmatization) করা
        text = " ".join([self.lemmatizer.lemmatize(word) for word in text.split()])
        
        return text

    def preprocess_dataframe(self, df: pd.DataFrame, col: str = 'review') -> pd.DataFrame:
        """নির্দিষ্ট কলামের ওপর টেক্সট প্রিপ্রসেসিং অ্যাপ্লাই করার মেথড।"""
        try:
            logging.info(f"Applying text preprocessing on column: '{col}'")
            
            # ডাটাফ্রেমের কপি তৈরি করা যাতে মেইন ডাটাতে কোনো ইমপ্যাক্ট না পড়ে
            df_copy = df.copy()
            
            # টেক্সট ক্লিনিং ফাংশন অ্যাপ্লাই করা
            df_copy[col] = df_copy[col].apply(self._clean_text)

            # ছোট সেন্টেন্স বাদ দেওয়ার লজিক (প্রয়োজন হলে নিচের কমেন্ট খুলে দিতে পারেন)
            # df_copy[col] = df_copy[col].apply(lambda x: np.nan if len(str(x).split()) < 3 else x)

            # NaN ভ্যালু থাকা রো (Rows) গুলো ড্রপ করা
            df_copy = df_copy.dropna(subset=[col])
            
            logging.info("Text preprocessing completed successfully for the dataframe.")
            return df_copy
            
        except KeyError as e:
            logging.error(f"Target column '{col}' not found in dataframe: {e}")
            raise
        except Exception as e:
            logging.error(f"Error occurred during dataframe preprocessing: {e}")
            raise


    def save_processed_data(self, train_processed_data  : pd.DataFrame, test_processed_data: pd.DataFrame):
        """প্রসেসড ডাটা সেভ করার মেথড।"""
        try:
            # ইন্টারিম ডিরেক্টরি তৈরি এবং প্রসেসড ডাটা সেভ করা
            os.makedirs(self.config.interim_data_dir, exist_ok=True)
            
            train_processed_data.to_parquet(self.config.transformed_train_path, index=False)
            test_processed_data.to_parquet(self.config.transformed_test_path, index=False)
            
            logging.info(f'Processed data successfully saved to: {self.config.interim_data_dir}')
        except Exception as e:
            logging.error(f"Error occurred while saving processed data: {e}")
            raise

    def initiate_data_transformation(self, target_column: str = 'review') -> tuple:
        """পুরো ডাটা ট্রান্সফরমেশন পাইপলাইনকে রান করার মেইন গেটওয়ে।"""
        try:
            logging.info("Data Transformation pipeline started.")
            
            # ১. ইনজেশন করা ডাটা লোড করা
            if not os.path.exists(self.config.train_data_path) or not os.path.exists(self.config.test_data_path):
                raise FileNotFoundError("Raw train or test parquet file missing in data/raw/ directory.")
                
            train_data = pd.read_parquet(self.config.train_data_path)
            test_data = pd.read_parquet(self.config.test_data_path)
            logging.info('Raw train and test data loaded properly into transformation module.')

            # ২. ট্রেন এবং টেস্ট ডাটা ট্রান্সফর্ম বা ক্লিন করা
            train_processed_data = self.preprocess_dataframe(train_data, col=target_column)
            test_processed_data = self.preprocess_dataframe(test_data, col=target_column)

            self.save_processed_data(train_processed_data, test_processed_data)
            
            logging.info(f'Processed data successfully saved to: {self.config.interim_data_dir}')
            return self.config.transformed_train_path, self.config.transformed_test_path

        except Exception as e:
            logging.error(f'Failed to complete the data transformation process: {e}')
            raise


if __name__ == '__main__':
    try:
        # কনফিগারেশন এবং ডাটা ট্রান্সফরমেশন অবজেক্ট ইনিশিয়েট করা
        config = DataTransformationConfig()
        data_transformation = DataTransformation(config=config)
        
        # পাইপলাইন রান করা (কলামের নাম 'review' পাস করা হয়েছে)
        train_path, test_path = data_transformation.initiate_data_transformation(target_column='review')
        
        print(f"Transformation successful! Processed data saved in: {config.interim_data_dir}")
        
    except Exception as e:
        print(f"Execution Error: {e}")
