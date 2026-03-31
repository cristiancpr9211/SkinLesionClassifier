import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import cv2
import base64
import io
import joblib
from torchvision import transforms
from model import SkinClassifier

# ── Globals ────────────────────────────────────────────────────────
_model  = None
_device = None

LABEL_NAMES = {0: 'Benigno', 1: 'Maligno'}
ADVICE = {
    0: 'La lesión presenta características benignas. Se recomienda revisión anual de rutina.',
    1: 'La lesión presenta características que requieren evaluación médica urgente.'
}


def cargar_modelo():
    global _model, _device

    _device = torch.device(
        'mps'  if torch.backends.mps.is_available()
        else 'cuda' if torch.cuda.is_available()
        else 'cpu'
    )

    _model = SkinClassifier()
    _model.load_state_dict(
        torch.load('models/skin_model.pt', map_location=_device)
    )
    _model.to(_device)
    _model.eval()
    print(f"✅ Modelo cargado en {_device}")


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """Aplica el mismo transform que en validación."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    return transform(img).unsqueeze(0)  # añade dimensión batch


# ── Grad-CAM ───────────────────────────────────────────────────────
class GradCAM:
    """
    Cómo funciona:
    1. Registramos hooks en la última capa convolucional
    2. Hacemos forward pass — el hook guarda las activaciones
    3. Hacemos backward pass — el hook guarda los gradientes
    4. El mapa de calor = promedio de gradientes × activaciones
    5. ReLU al final — solo nos interesan las activaciones positivas
    6. Redimensionamos a 224×224 y superponemos sobre la imagen
    """
    def __init__(self, model):
        self.model       = model
        self.activations = None
        self.gradients   = None

        # En EfficientNet-B0 de timm, la última conv está aquí
        target_layer = model.backbone.conv_head

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor):
        """Devuelve el heatmap como numpy array [0-255]."""
        self.model.zero_grad()
        output = self.model(input_tensor)
        output.backward()

        # Promedio global de gradientes por canal
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # Combinación lineal ponderada de activaciones
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)

        # Normalizar a [0, 1]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        # Redimensionar a 224×224
        cam_np = cam.squeeze().cpu().numpy()
        cam_resized = cv2.resize(cam_np, (224, 224))

        return (cam_resized * 255).astype(np.uint8)


def apply_heatmap(original_bytes: bytes, heatmap: np.ndarray) -> str:
    """
    Superpone el heatmap sobre la imagen original.
    Devuelve base64 para enviarlo directamente al frontend
    sin necesidad de guardar archivos en disco.
    """
    # Imagen original redimensionada
    img = Image.open(io.BytesIO(original_bytes)).convert('RGB')
    img = img.resize((224, 224))
    img_np = np.array(img)

    # Colormap JET: azul=frío (poco relevante) → rojo=caliente (muy relevante)
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_rgb   = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Mezcla: 60% imagen original + 40% heatmap
    overlay = cv2.addWeighted(img_np, 0.6, heatmap_rgb, 0.4, 0)

    # Convertir a base64
    result_img = Image.fromarray(overlay)
    buffer     = io.BytesIO()
    result_img.save(buffer, format='JPEG', quality=85)
    encoded    = base64.b64encode(buffer.getvalue()).decode('utf-8')

    return f"data:image/jpeg;base64,{encoded}"


def predecir(image_bytes: bytes) -> dict:
    """Pipeline completo: imagen → predicción + Grad-CAM."""
    tensor = preprocess_image(image_bytes).to(_device)

    # Necesitamos gradientes para Grad-CAM
    tensor.requires_grad_(True)

    grad_cam = GradCAM(_model)

    with torch.enable_grad():
        logit = _model(tensor)
        prob  = torch.sigmoid(logit).item()

    label     = 1 if prob >= 0.5 else 0
    heatmap   = grad_cam.generate(tensor)
    gradcam_b64 = apply_heatmap(image_bytes, heatmap)

    return {
        "label":       label,
        "label_name":  LABEL_NAMES[label],
        "probability": round(prob, 4),
        "confidence":  round(prob if label == 1 else 1 - prob, 4),
        "advice":      ADVICE[label],
        "gradcam_img": gradcam_b64,
    }