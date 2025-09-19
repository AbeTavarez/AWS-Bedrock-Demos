## Create virtual environment
win: python -m venv .venv
mac: python3 -m venv .venv

## Activate virtual environment
win: source .venv\Scripts\activate
mac: source .venv/bin/activate

## Installation

pip install boto3

### Credentials Folder

Mac: ~/.aws/credentials
Win: c:\Users\Name\.aws\credentials

## CLI Commands:
aws bedrock list-foundation-models
aws bedrock get-foundation-model

## Selecting a model

find the modelName, eg. 'Titan Nova Lite'
use the modelId, eg. 'amazon.nova-lite-v1:0:24k'

```python
bedrock.get_foundation_model(modelIdentifier="amazon.titan-text-express-v1")
```

======== Important! ==========
different models have different parameter (eg. top_p, TopP)
https://docs.aws.amazon.com/bedrock/

```python
# Connect to bedrock service
bedrock = boto3.client(service_name="bedrock", region_name="us-east-1")

# Create a bedrock runtime
bedrock_runtime = boto3.client(service_name="bedrock-runtime", region_name="us-east-1")


# Create JSON body object for the request
body = json.dumps(
    {
        "inputText": query,
        "textGenerationConfig": {
            "maxTokenCount": 500,
            "stopSequences": [],
            "temperature": 0.1,
            "topP": 0.001,
        },
    }
)

response = bedrock_runtime.invoke_model(
    body=body,
    modelId="amazon.titan-text-lite-v1",
    accept="application/json",
    contentType="application/json",
)

print(response)
```

