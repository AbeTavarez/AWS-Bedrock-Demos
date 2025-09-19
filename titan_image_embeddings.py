import boto3
import json
import base64

# import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

bedrock = boto3.client(service_name="bedrock-runtime", region_name="us-east-1")

images = ["images/1.png", "images/2.png", "images/3.png", "images/4.png"]


def createImageEmbeddings(image_path: str) -> list:
    """creates image embeddings"""
    with open(image_path, "rb") as f:
        base64_image = base64.b64encode(f.read()).decode("utf-8")

    response = bedrock.invoke_model(
        body=json.dumps(
            {
                "inputImage": base64_image,
            }
        ),
        modelId="amazon.titan-embed-image-v1",
        accept="application/json",
        contentType="application/json",
    )

    response_body = json.loads(response.get("body").read())

    return response_body["embedding"]


# Images embeddings
images_embeddings = []
for image in images:
    images_embeddings.append({
        "path": image, 
        "embedding": createImageEmbeddings(image)
    })

# Create target image embedding
target_image = createImageEmbeddings("image.png")

# print("IMAGES EMBEDDINGS: ", images_embeddings)
# print("TARGET IMAGE: ", target_image)

# Similarities
similarities = []
for similarity in images_embeddings:
    similarities.append(
        {
            "image": similarity,
            "similarity": cosine_similarity([target_image], [similarity["embedding"]]),
        }
    )

print("SIMILARITIES: ", similarities)

similarities.sort(key=lambda x: x["similarity"], reverse=True)

# print("SORTED SIMILARITIES: ", similarities)

print(f"SIMILARITIES OF {target_image} with:\n")
for similarity in similarities:
    print(
        f"Image: {similarity['image']['path']}, Similarity: {similarity['similarity'][0][0]}"
    )
