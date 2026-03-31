from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import os
from predict import cargar_modelo, predecir

app = FastAPI(title="Skin Lesion Classifier", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup():
    if os.path.exists("models/skin_model.pt"):
        cargar_modelo()
    else:
        print("⚠️  Modelo no encontrado. Ejecuta: python model.py")

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    # Validar que es una imagen
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "El archivo debe ser una imagen")

    # Limitar tamaño a 10MB
    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(400, "Imagen demasiado grande (máx 10MB)")

    try:
        resultado = predecir(image_bytes)
        return resultado
    except Exception as e:
        raise HTTPException(500, detail=str(e))

@app.get("/api/model/info")
def model_info():
    return {
        "modelo":       "EfficientNet-B0",
        "parametros":   "5.3M",
        "tamanio_mb":   20,
        "auc":          0.9382,
        "clases":       ["Benigno", "Maligno"],
        "input_size":   "224×224px",
        "device":       "CPU / MPS / CUDA",
        "tecnicas":     ["Transfer Learning", "Grad-CAM", "Weighted Loss"]
    }