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

chat_history = []


def get_config():
    return json.dumps(
        {
            "inputText": "\n".join(
                [f"{message['role']}: {message['content']}" for message in chat_history]
            ),
            "textGenerationConfig": {
                "maxTokenCount": 512,
                "stopSequences": [],
                "temperature": 1.0,
                "topP": 0.9,
            },
        }
    )


print("Hello, how can I help you?")

while True:
    user_input = input("User: ")

    if user_input.lower() == "exit":
        break

    chat_history.append({"role": "user", "content": user_input})

    response = bedrock.invoke_model(
        body=get_config(),
        modelId=titan_model_id,
        accept="application/json",
        contentType="application/json",
    )

    response_body = json.loads(response.get("body").read())

    completion = {
        "role": "bot",
        "content": response_body.get("results")[0].get("outputText").strip(),
    }
    chat_history.append(completion)

    print(f"Bot: {response_body.get('results')[0].get('outputText')}")
