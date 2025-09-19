import boto3
import json

######################################################
# This example shows how to create a text embedding. # 
######################################################

# Create Bedrock Client
bedrock = boto3.client(service_name="bedrock-runtime", region_name="us-east-1")

# Prompt or question
text = "What are the different services that you offer?"

# Request body
body = json.dumps({"inputText": text})

# Invoke model
response = bedrock.invoke_model(
    body=body,
    modelId="amazon.titan-embed-text-v1",
    accept="application/json",
    contentType="application/json",
)

# Parse response
response_body = json.loads(response.get("body").read())

# Extract embedding
embedding = response_body.get("embedding")

# Extract size
vector_size = len(embedding)

# Print
print(f"Generated embedding: {embedding} of vector size: {vector_size}")
