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

llama_model_id = "meta.llama3-8b-instruct-v1:0"

prompt = """
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

write a joke about AI and programmers<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

llama_model_config = json.dumps(
    {
        "prompt": prompt,
        "temperature": 1.0,
        "top_p": 0.9,
        # "max_gen_tokens": 512,
        # "stop_sequences": [],
    }
)

response = bedrock.invoke_model(
    body=llama_model_config,
    modelId=llama_model_id,
    accept="application/json",
    contentType="application/json",
)

response_body = json.loads(response.get("body").read())

logging.info(response_body.get("generation"))
