import boto3
import json 
from botocore.exceptions import ClientError
import base64

bedrock = boto3.client(
    service_name='bedrock-runtime',
    region_name='us-east-1'
)

with open("image.png", "rb") as f:
    image = base64.b64encode(f.read()).decode("utf-8")

    
stability_model_config = json.dumps({
    "taskType": "INPAINTING",
    "inPaintingParams": {
        "image": image,                         
        "text": "Change the color of the spheres to blue",
        "negativeText": "bad quality, low res",        
        "maskPrompt": "spheres",                      
        # "maskImage": "base64-encoded string",   
        "returnMask": False # False by default                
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

base64_image = response_body['images'][0]
print(base64_image)

edited_image = base64.b64decode(base64_image)

with open('edited_image.png', 'wb') as f:
    f.write(edited_image)

