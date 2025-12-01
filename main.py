from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import torch
from torchvision import transforms
from PIL import Image
import io

app = FastAPI()

# ======================================================
# 1. Load Model
# ======================================================
model_path = "models/gemstone_mobilenet.pth"

# Kalau model kamu MobileNetV2, pakai ini:
from torchvision.models import mobilenet_v2

model = mobilenet_v2(num_classes=87)
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

# Transformasi input
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# ======================================================
# 2. Endpoint predict
# ======================================================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        img_bytes = await file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img = transform(img).unsqueeze(0)

        with torch.no_grad():
            output = model(img)
            _, pred = torch.max(output, 1)

        return {"predicted_class": int(pred.item())}

    except Exception as e:
        return JSONResponse({"error": str(e)})
