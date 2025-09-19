import boto3
import json 
from botocore.exceptions import ClientError
import base64

bedrock = boto3.client(
    service_name='bedrock-runtime',
    region_name='us-east-1'
)

stability_model_config = json.dumps({
    "taskType": "TEXT_IMAGE",
    "textToImageParams": {
        "text": "Anime style photo of a long green dragon with red eyes, and 7 large orange crystal spheres",      
        # "negativeText": "string"
    },
    "imageGenerationConfig": {
        "quality": "standard",
        "numberOfImages": 1,
        "height": 512,
        "width": 512,
        "cfgScale": 8.0,
        "seed": 42
    }
})


response = bedrock.invoke_model(
    body=stability_model_config,
    modelId='amazon.titan-image-generator-v1',
    accept='application/json',
    contentType='application/json'
)

response_body = json.loads(response.get('body').read())

print(response_body['images'][0])

base64_image = response_body['images'][0]
print(base64_image)

image = base64.b64decode(base64_image)

with open('image.png', 'wb') as f:
    f.write(image)

