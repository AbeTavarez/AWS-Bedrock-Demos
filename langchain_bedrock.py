from langchain_aws import BedrockLLM as Bedrock
from langchain_core.prompts import ChatPromptTemplate

import boto3

# Create bedrock client
bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name="us-east-1",
)

# Create LLM
model = Bedrock(model_id="amazon.titan-text-express-v1", client=bedrock)

# Create prompt template
prompt_template = ChatPromptTemplate.from_messages(
    [
        {
            "role": "system",
            "content": "You are a helpful assistant. Your task is to answer user's questions about Amazon Web Services.",
        },
        {"role": "human", "content": "{question}"},
    ]
)

# Create chain
chain = prompt_template | model


result = chain.invoke({"question": "What is Amazon Bedrock?"})
print(result)
