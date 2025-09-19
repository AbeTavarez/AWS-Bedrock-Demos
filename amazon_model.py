import boto3
import logging
import json
from botocore.exceptions import ClientError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name="us-east-1",
)

titan_model_id = "amazon.titan-text-express-v1"

titan_model_config = json.dumps(
    {
        "inputText": "write a joke about AI and programmers",
        "textGenerationConfig": {
            "maxTokenCount": 512,
            "stopSequences": [],
            "temperature": 1.0,
            "topP": 0.9,
        },
    }
)

response = bedrock.invoke_model(
    body=titan_model_config,
    modelId=titan_model_id,
    accept="application/json",
    contentType="application/json",
)

response_body = json.loads(response.get("body").read())

logging.info(response_body.get("results")[0].get("outputText"))
