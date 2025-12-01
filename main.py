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

from torchvision.models import mobilenet_v2
model = mobilenet_v2(num_classes=87)
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

# Daftar label kelas
class_names = [
    'Alexandrite', 'Almandine', 'Amazonite', 'Amber', 'Amethyst', 'Ametrine',
    'Andalusite', 'Andradite', 'Aquamarine', 'Aventurine Green', 
    'Aventurine Yellow', 'Benitoite', 'Beryl Golden', 'Bixbite', 'Bloodstone',
    'Blue Lace Agate', 'Carnelian', 'Cats Eye', 'Chalcedony', 
    'Chalcedony Blue', 'Chrome Diopside', 'Chrysoberyl', 'Chrysocolla',
    'Chrysoprase', 'Citrine', 'Coral', 'Danburite', 'Diamond', 'Diaspore',
    'Dumortierite', 'Emerald', 'Fluorite', 'Garnet Red', 'Goshenite',
    'Grossular', 'Hessonite', 'Hiddenite', 'Iolite', 'Jade', 'Jasper', 
    'Kunzite', 'Kyanite', 'Labradorite', 'Lapis Lazuli', 'Larimar',
    'Malachite', 'Moonstone', 'Morganite', 'Onyx Black', 'Onyx Green',
    'Onyx Red', 'Opal', 'Pearl', 'Peridot', 'Prehnite', 'Pyrite', 'Pyrope',
    'Quartz Beer', 'Quartz Lemon', 'Quartz Rose', 'Quartz Rutilated',
    'Quartz Smoky', 'Rhodochrosite', 'Rhodolite', 'Rhodonite', 'Ruby',
    'Sapphire Blue', 'Sapphire Pink', 'Sapphire Purple', 'Sapphire Yellow',
    'Scapolite', 'Serpentine', 'Sodalite', 'Spessartite', 'Sphene', 'Spinel',
    'Spodumene', 'Sunstone', 'Tanzanite', 'Tigers Eye', 'Topaz', 'Tourmaline',
    'Tsavorite', 'Turquoise', 'Variscite', 'Zircon', 'Zoisite'
]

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
            pred_idx = int(pred.item())
            pred_label = class_names[pred_idx]

        return {
            "predicted_index": pred_idx,
            "predicted_label": pred_label
        }

    except Exception as e:
        return JSONResponse({"error": str(e)})
