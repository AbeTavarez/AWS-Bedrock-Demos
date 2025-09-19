import boto3
import json
from sklearn.metrics.pairwise import cosine_similarity

# Create Bedrock Client
bedrock = boto3.client(service_name="bedrock-runtime", region_name="us-east-1")

# Prompt or question
# question = "Which AWS service can i use to build an API?"
# question = "Which AWS service can i use to train a model?"
question = "Which AWS service can i use to build a chatbot?"

# List of services
aws_services = [
    "Amazon Bedrock: A fully managed service offering high-performing foundation models from leading AI companies via a single API, enabling generative AI applications with security and privacy.",
    "Amazon SageMaker: A fully managed service to build, train, and deploy machine learning models with managed infrastructure and workflows.",
    "Amazon API Gateway: A fully managed service to create, publish, maintain, monitor, and secure APIs at any scale, supporting RESTful and WebSocket APIs.",
    "Amazon DynamoDB: A fully managed NoSQL database service providing fast and predictable performance with seamless scalability.",
    "Amazon Kendra: An intelligent search service using NLP and machine learning to provide powerful search capabilities across various organizational data sources."
]

def create_text_embedding(text: str) -> list:
    """Create text embedding"""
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
    return response_body.get("embedding")


# ====== Create question embedding ================
question_embedding = create_text_embedding(question)

# Extract size
vector_size = len(question_embedding)

# Print
print(f"Generated question embedding: {question_embedding} of vector size: {vector_size}")

# ====== Create service embeddings ================
service_embeddings = []
for service in aws_services:
    service_embeddings.append({
        "service": service,
        "embedding": create_text_embedding(service)
    })

# Print
print(f"Generated service embeddings: {service_embeddings}")

# ====== Calculate similarities ================
similarities = []
for service_embedding in service_embeddings:
    similarities.append({
        "service": service_embedding["service"],
        "similarity": cosine_similarity([question_embedding], [service_embedding["embedding"]])[0][0]
    })

similarities = sorted(similarities, key=lambda x: x["similarity"], reverse=True)

print(f"Calculated similarities: {similarities}")