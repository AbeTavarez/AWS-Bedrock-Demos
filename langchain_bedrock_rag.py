from langchain_aws import BedrockLLM as Bedrock
from langchain_aws import BedrockEmbeddings
from langchain_community.vectorstores import FAISS
import boto3

# pip install faiss-cpu

# Sample data
data = [
    "Amazon Bedrock is a fully managed service that provides access to a selection of foundation models (FMs) from Amazon and leading AI companies through a single API.",
    
    "Bedrock offers access to a diverse range of FMs, including models from AI21 Labs, Anthropic, Cohere, Meta, Mistral AI, Stability AI, and Amazon's own Titan models.",
    
    "Users can personalize and fine-tune FMs with their own data using techniques like fine-tuning and Retrieval Augmented Generation (RAG).",
    
    "Amazon Bedrock prioritizes data security and privacy, offering features like encryption of data in transit and at rest, access controls, and compliance with industry standards like ISO, SOC, CSA STAR Level 2, GDPR, and HIPAA.",
    
    "Bedrock enables the creation of AI agents that can perform complex, multi-step tasks by breaking them down into logical steps, making decisions, and executing actions autonomously, without human intervention.",    
]

# Create Bedrock Client
bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name="us-east-1",
)

# Create LLM
model = Bedrock(model_id="amazon.titan-text-express-v1", client=bedrock)

# Create embedding model
text_embeddings_model = BedrockEmbeddings(model_id="amazon.titan-embed-text-v1", client=bedrock)

# Create Vector Store
vector_store = FAISS.from_texts(data, text_embeddings_model)

# Create retriever
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 2})

# result = retriever.invoke("What is Amazon Bedrock?")
# result = retriever.invoke("What can you do with Amazon Bedrock?")
result = retriever.invoke("What does Amazon Bedrock prioritizes?")

print(f"\n\n{result}")