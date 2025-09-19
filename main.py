import boto3
import logging
import json 
from botocore.exceptions import ClientError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

bedrock = boto3.client(
    service_name='bedrock',
    region_name='us-east-1',
)

def list_foundational_model():
    """List all foundational models"""
    models = bedrock.list_foundation_models()
    for model in models.get('modelSummaries'):
        # logger.info(model.get('modelId'))
        logger.info(model)

def get_foundational_model(modelId):
    """Provides information about a foundation model"""
    model = bedrock.get_foundation_model(modelIdentifier=modelId)
    logger.info(model)        

def main():
    print("=========================================")
    # list_foundational_model()
    get_foundational_model('amazon.titan-tg1-large')
    


if __name__ == "__main__":
    main()
