import torch
from pathlib import Path
from src.model import EuroSATCNN
from src.validation import build_reference_features

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "eurosat_cnn.pt"
DATASET_PATH = BASE_DIR / "data" / "EuroSAT_RGB"
REFERENCE_PATH = BASE_DIR / "models" / "reference_features.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EuroSATCNN().to(device)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device, weights_only=True)
)
model.eval()

reference_features = build_reference_features(
    model, DATASET_PATH, device
)

torch.save(reference_features, REFERENCE_PATH)

print("Reference features saved successfully!")
print("Shape:", reference_features.shape)