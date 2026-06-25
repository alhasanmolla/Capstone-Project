import numpy as np
import pandas as pd
import pickle
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import logging
import mlflow
import mlflow.sklearn
import dagshub
import os
from src.logger import logging


# Below code block is for production use
# -------------------------------------------------------------------------------------
# Set up DagsHub credentials for MLflow tracking
# dagshub_token = os.getenv("CAPSTONE_TEST")
# if not dagshub_token:
#     raise EnvironmentError("CAPSTONE_TEST environment variable is not set")

# os.environ["MLFLOW_TRACKING_USERNAME"] = dagshub_token
# os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token

# dagshub_url = "https://dagshub.com"
# repo_owner = "alhasannur99"   # change your github name here
# repo_name = "Capstone-Project"  # change your repository name here

# # Set up MLflow tracking URI
# mlflow.set_tracking_uri(f'{dagshub_url}/{repo_owner}/{repo_name}.mlflow')
# -------------------------------------------------------------------------------------

# Below code block is for local use
# -------------------------------------------------------------------------------------
mlflow.set_tracking_uri('https://dagshub.com/alhasannur99/Capstone-Project.mlflow')
dagshub.init(repo_owner='alhasannur99', repo_name='Capstone-Project', mlflow=True)
# -------------------------------------------------------------------------------------



class ModelEvaluationConfig:
    def __init__(self):
        # read model from trained_model
        self.model_path = os.path.join("./models", "model.pkl")
        # read processed test data from processed data
        self.processed_test_path = os.path.join("./data","processed", "test_features.parquet")
        

        # save report files
        self.reports_dir = os.path.join("./reports")
        self.metrics_path = os.path.join(self.reports_dir, "metrics.json")
        self.model_info_path = os.path.join(self.reports_dir, "model_info.json")    



class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config

    # Load the trained model
    def load_model(self, file_path: str):
        """Load the trained model from a file."""
        try:
            with open(file_path, 'rb') as file:
                model = pickle.load(file)
            logging.info('Model loaded from %s', file_path)
            return model
        except FileNotFoundError:
            logging.error('File not found: %s', file_path)
            raise
        except Exception as e:
            logging.error('Unexpected error occurred while loading the model: %s', e)
            raise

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

    def evaluate_model(self, clf, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """Evaluate the model and return the evaluation metrics."""
        try:
            y_pred = clf.predict(X_test)
            y_pred_proba = clf.predict_proba(X_test)[:, 1]

            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_pred_proba)

            metrics_dict = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'auc': auc
            }
            logging.info('Model evaluation metrics calculated')
            return metrics_dict
        except Exception as e:
            logging.error('Error during model evaluation: %s', e)
            raise

    def save_metrics(self, metrics: dict, file_path: str) -> None:
        """Save the evaluation metrics to a JSON file."""
        try:
            with open(file_path, 'w') as file:
                json.dump(metrics, file, indent=4)
            logging.info('Metrics saved to %s', file_path)
        except Exception as e:
            logging.error('Error occurred while saving the metrics: %s', e)
            raise

    def save_model_info(self, run_id: str, model_path: str, file_path: str) -> None:
        """Save the model run ID and path to a JSON file."""
        try:
            model_info = {'run_id': run_id, 'model_path': model_path}
            with open(file_path, 'w') as file:
                json.dump(model_info, file, indent=4)
            logging.info('Model info saved to %s', file_path)
        except Exception as e:
            logging.error('Error occurred while saving the model info: %s', e)
            raise


    def initiate_model_evaluation(self) -> None:
        mlflow.set_experiment("my-dvc-pipeline")
        with mlflow.start_run() as run:  # Start an MLflow run
            try:
                clf = self.load_model(self.config.model_path)
                test_data = self.load_data(self.config.processed_test_path)
            
                X_test = test_data.iloc[:, :-1].values
                y_test = test_data.iloc[:, -1].values

                metrics = self.evaluate_model(clf, X_test, y_test)
            
                self.save_metrics(metrics, self.config.metrics_path)
            
            # Log metrics to MLflow
                for metric_name, metric_value in metrics.items():
                    mlflow.log_metric(metric_name, metric_value)
            
            # Log model parameters to MLflow
                if hasattr(clf, 'get_params'):
                    params = clf.get_params()
                    for param_name, param_value in params.items():
                        mlflow.log_param(param_name, param_value)
            
            # Log model to MLflow
                mlflow.sklearn.log_model(clf, "model")
            
            # Save model info
                self.save_model_info(run.info.run_id, "model", self.config.model_info_path)
            
            # Log the metrics file to MLflow
                mlflow.log_artifact(self.config.metrics_path)

            except Exception as e:
                logging.error('Failed to complete the model evaluation process: %s', e)
                print(f"Error: {e}")



if __name__ == "__main__":
    model_evaluation_config = ModelEvaluationConfig()
    model_evaluation = ModelEvaluation(model_evaluation_config)
    model_evaluation.initiate_model_evaluation()