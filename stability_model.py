import boto3
import json 
from botocore.exceptions import ClientError
import base64

bedrock = boto3.client(
    service_name='bedrock-runtime',
    region_name='us-east-1'
)

stability_model_config = json.dumps({
    "text_prompts": [
        {"text": "a photo of a long green dragon with red eyes, and 7 large orange crystal spheres"}
    ],
    "height": 512,
    "width": 512,
    "cfg_scale": 10,
    "style_preset": "anime",
    "steps": 40,
})


response = bedrock.invoke_model(
    body=stability_model_config,
    modelId='stability.stable-diffusion-xl-v1',
    accept='application/json',
    contentType='application/json'
)

response_body = json.loads(response.get('body').read())

print(response_body['result'])

base64_image = response_body.get('artifacts')[0].get('base64')
print(base64_image)

image = base64.b64decode(base64_image)

with open('image.png', 'wb') as f:
    f.write(image)

