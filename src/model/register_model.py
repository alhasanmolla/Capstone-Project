# register model

import json
import mlflow
import logging
from src.logger import logging
import os
import dagshub


import warnings
warnings.simplefilter("ignore", UserWarning)
warnings.filterwarnings("ignore")

# Below code block is for production use
# -------------------------------------------------------------------------------------
# Set up DagsHub credentials for MLflow tracking
# dagshub_token = os.getenv("CAPSTONE_TEST")
# if not dagshub_token:
#     raise EnvironmentError("CAPSTONE_TEST environment variable is not set")

# os.environ["MLFLOW_TRACKING_USERNAME"] = dagshub_token
# os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token

# dagshub_url = "https://dagshub.com"
# repo_owner = "alhasannur99"
# repo_name = "Capstone-Project"
# # Set up MLflow tracking URI
# mlflow.set_tracking_uri(f'{dagshub_url}/{repo_owner}/{repo_name}.mlflow')
# -------------------------------------------------------------------------------------


# Below code block is for local use
# -------------------------------------------------------------------------------------
mlflow.set_tracking_uri('https://dagshub.com/alhasannur99/Capstone-Project.mlflow')
dagshub.init(repo_owner='alhasannur99', repo_name='Capstone-Project', mlflow=True)
# -------------------------------------------------------------------------------------



class ModelRegistrationConfig:
    def __init__(self):
        self.model_path = os.path.join("./models", "model.pkl")
        self.metrics_path = os.path.join("./models", "metrics.json")
        self.model_info_path = os.path.join("./reports", "model_info.json") 


class ModelRegistration:
    def __init__(self, config: ModelRegistrationConfig):
        self.config = config
    
    def load_model_info(self, file_path: str) -> dict:
        """Load the model info from a JSON file."""
        try:
            with open(file_path, 'r') as file:
                model_info = json.load(file)
            logging.debug('Model info loaded from %s', file_path)
            return model_info
        except FileNotFoundError:
            logging.error('File not found: %s', file_path)
            raise
        except Exception as e:
            logging.error('Unexpected error occurred while loading the model info: %s', e)
            raise

    def register_model(self, model_name: str, model_info: dict):
        """Register the model to the MLflow Model Registry."""
        try:
            model_uri = f"runs:/{model_info['run_id']}/{model_info['model_path']}"
        
            # Register the model
            model_version = mlflow.register_model(model_uri, model_name)
        
            # Transition the model to "Staging" stage
            client = mlflow.tracking.MlflowClient()
            client.transition_model_version_stage(
                name=model_name,
                version=model_version.version,
                stage="Staging"
            )
        
            logging.debug(f'Model {model_name} version {model_version.version} registered and transitioned to Staging.')
        except Exception as e:
            logging.error('Error during model registration: %s', e)
            raise

    def initiate_model_registration(self):
        try:
            model_info_path = self.config.model_info_path
            model_info = self.load_model_info(model_info_path)
            
            model_name = "my_model"
            self.register_model(model_name, model_info)
        except Exception as e:
            logging.error('Failed to complete the model registration process: %s', e)
            raise





if __name__ == "__main__":
    config = ModelRegistrationConfig()
    model_registration = ModelRegistration(config)
    model_registration.initiate_model_registration() 