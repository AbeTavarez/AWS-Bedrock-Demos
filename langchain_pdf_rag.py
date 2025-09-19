from langchain_aws import BedrockLLM as Bedrock
from langchain_aws import BedrockEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain import hub
import boto3

# pip install faiss-cpu pypdf


# Create Bedrock Client
bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name="us-east-1",
)

# Create LLM
llm = Bedrock(model_id="amazon.titan-text-express-v1", client=bedrock)

# Create embedding model
text_embeddings_model = BedrockEmbeddings(model_id="amazon.titan-embed-text-v1", client=bedrock)

# Create pdf loader
pdf_loader = PyPDFLoader("./Amazon Bedrock - User Guide.pdf")

# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

# Load pdf document
docs = pdf_loader.load_and_split(text_splitter)
# print(f"\n\nChunks: {docs}")

# Create Vector Store
vector_store = FAISS.from_documents(docs, text_embeddings_model)

# Create retriever
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# Invoke retriever
# retrieved_docs = retriever.invoke("What is the process of building a RAG?")
# retrieved_docs = retriever.invoke("What is Provisioned Throughput?")
# retrieved_docs = retriever.invoke("What is Model Inference?")
retrieved_docs = retriever.invoke("Tell me an example of a model customization method?")
print(f"\n\n Retrieved Docs: {retrieved_docs}")

# result = []
# for doc in retrieved_docs:
#     result.append(doc.page_content)
# print(f"\n\nResults: {result}")

# Create Prompt Template
prompt_template = ChatPromptTemplate.from_messages([
    {
        "role": "system",
        "content": "You are a helpful assistant. Your task is to answer user's questions based on the context provided: {context}. if you can't answer the question from the provided context, say 'I don't know"
    },
    {
        "role": "human",
        "content": "{question}"
    }
])

# Create chain
chain = prompt_template | llm
# prompt = hub.pull("rlm/rag-prompt")
# chain = prompt | model

# Invoke chain
result = chain.invoke({
    "context": retrieved_docs,
    "question": "Tell me an example of a model customization method?"
})

print(f"\n\nAnswer: {result}")

# def main(user_question: str):
#     retrieved_docs = retriever.invoke(user_question)
#     result = chain.invoke({
#         "context": retrieved_docs,
#         "question": user_question
#     })
#     return result

# if __name__ == "__main__":
#     main("What is Provisioned Throughput?")