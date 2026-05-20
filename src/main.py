# =========================================
# IMPORTS
# =========================================

from fastapi import FastAPI, UploadFile, File

import io

import torch
import torch.nn as nn

from PIL import Image

from torchvision import transforms
from torchvision import models


# =========================================
# FASTAPI APP
# =========================================

app = FastAPI()


# =========================================
# TRANSFORM
# =========================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor()

])


# =========================================
# LOAD MOBILENETV2
# =========================================

model = models.mobilenet_v2(

    pretrained=False
)

# Son layer değiştir
model.classifier[1] = nn.Linear(

    model.last_channel,

    2
)

# Trained model yükle
model.load_state_dict(

    torch.load(

        "models/food_cnn.pth",

        map_location=torch.device("cpu")
    )
)

model.eval()


# =========================================
# CLASS NAMES
# =========================================

classes = [

    "FOOD",

    "NON_FOOD"
]


# =========================================
# ROOT ENDPOINT
# =========================================

@app.get("/")

def home():

    return {

        "message": "Food Detection API Running"
    }


# =========================================
# PREDICT ENDPOINT
# =========================================

@app.post("/predict")

async def predict(file: UploadFile = File(...)):

    print(file.filename)

    print(file.content_type)

    # Dosyayı oku
    image_bytes = await file.read()

    # Image kontrolü
    try:

        image = Image.open(

            io.BytesIO(image_bytes)

        ).convert("RGB")

    except Exception as e:

        return {

            "error": "Invalid image file",

            "details": str(e)
        }

    # Transform
    image_tensor = transform(image)

    # Batch dimension ekle
    image_tensor = image_tensor.unsqueeze(0)

    # Prediction
    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(probabilities, 1)

    predicted_class = classes[predicted.item()]

    confidence_score = confidence.item() * 100

    # Threshold
    accepted = confidence_score >= 70

    # Response
    return {

        "prediction": predicted_class,

        "confidence": round(confidence_score, 2),

        "accepted": accepted
    }