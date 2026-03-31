import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import timm
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# ── Paths ──────────────────────────────────────────────────────────
DATA_CSV   = "data/HAM10000_metadata.csv"
IMG_DIRS   = [
    "data/HAM10000_images_part_1",
    "data/HAM10000_images_part_2"
]
MODELS_DIR = "models"

# ── Mapeo maligno/benigno ──────────────────────────────────────────
# Simplificamos 7 clases → 2 
# Maligno = requiere atención médica urgente
# Benigno = generalmente no peligroso
LABEL_MAP = {
    'mel':   1,   # Melanoma              → maligno
    'bcc':   1,   # Carcinoma basocelular → maligno
    'akiec': 1,   # Queratosis actínica   → maligno (pre-maligno)
    'bkl':   0,   # Queratosis benigna    → benigno
    'df':    0,   # Dermatofibroma        → benigno
    'vasc':  0,   # Lesión vascular       → benigno
    'nv':    0,   # Nevus melanocítico    → benigno
}

LABEL_NAMES = {0: 'Benigno', 1: 'Maligno'}

class SkinDataset(Dataset):
   
    def __init__(self, df, img_dirs, transform=None):
        self.df        = df.reset_index(drop=True)
        self.img_dirs  = img_dirs
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        img_id   = row['image_id']
        label    = row['label']

        # Buscar la imagen en ambas carpetas
        img_path = None
        for d in self.img_dirs:
            p = os.path.join(d, f"{img_id}.jpg")
            if os.path.exists(p):
                img_path = p
                break

        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.float32)
    
    # ── Transforms ────────────────────────────────────────────────────
def get_transforms(phase: str):
    """
    phase='train': augmentación agresiva para evitar overfitting
    phase='val':   solo resize y normalización — sin augmentación
    
    Por qué 224x224: es el tamaño estándar de ImageNet en el que
    EfficientNet-B0 fue preentrenado. Cambiarlo rompe los pesos.
    
    Por qué estos valores de mean/std:
    Son los de ImageNet. Como usamos Transfer Learning, debemos
    normalizar igual que cuando el modelo fue entrenado originalmente.
    """
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    if phase == 'train':
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            # ColorJitter simula diferentes condiciones de iluminación
            # y tipos de cámara dermatoscópica
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2,
                saturation=0.2, hue=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ])

# ── Modelo ────────────────────────────────────────────────────────
class SkinClassifier(nn.Module):
    """
    EfficientNet-B0 con Transfer Learning.
    
    Estrategia de fine-tuning en 2 fases:
    Fase 1 (primeras epochs): solo entrenamos el clasificador final.
              El backbone está congelado — aprendemos las features
              de alto nivel de ImageNet.
    Fase 2 (últimas epochs): descongelamos el backbone completo
              (unfreeze) y entrenamos todo con lr muy pequeño.
              Esto adapta los pesos de ImageNet a piel humana.
    
    Por qué no entrenar todo desde el principio:
    Con pocas imágenes, el gradiente destruye los pesos de ImageNet
    antes de que el clasificador converja. 2 fases es más estable.
    """
    def __init__(self, num_classes=1):
        super().__init__()
        # pretrained=True descarga pesos de ImageNet (~20MB)
        self.backbone = timm.create_model(
            'efficientnet_b0', pretrained=True, num_classes=0
        )
        # num_classes=0 → elimina la cabeza original de ImageNet
        # y nos devuelve el backbone puro (features)

        # Cabeza nueva para nuestro problema binario
        in_features = self.backbone.num_features  # 1280 para B0
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
            # Sin sigmoid aquí — BCEWithLogitsLoss lo hace internamente
            # más estable numéricamente
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features).squeeze(1)

    def freeze_backbone(self):
        """Congela el backbone para entrenar solo el clasificador."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Descongela todo para fine-tuning completo."""
        for param in self.backbone.parameters():
            param.requires_grad = True


# ── Entrenamiento ─────────────────────────────────────────────────
def train_save():
    device = torch.device(
        'mps' if torch.backends.mps.is_available()   # Mac M1/M2
        else 'cuda' if torch.cuda.is_available()     # NVIDIA GPU
        else 'cpu'                                    # CPU (hackathon)
    )
    print(f"Usando device: {device}")

    # ── Preparar datos ─────────────────────────────────────────────
    df = pd.read_csv(DATA_CSV)
    df['label'] = df['dx'].map(LABEL_MAP)

    print("\nDistribución de clases:")
    print(df['dx'].value_counts())
    print(f"\nMalignos: {df['label'].sum()} | Benignos: {(df['label']==0).sum()}")

    # Stratified split — mantiene proporción de clases en train y val
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df['label']
    )
    print(f"\nTrain: {len(train_df)} | Val: {len(val_df)}")

    # ── Datasets y loaders ────────────────────────────────────────
    train_ds = SkinDataset(train_df, IMG_DIRS, get_transforms('train'))
    val_ds   = SkinDataset(val_df,   IMG_DIRS, get_transforms('val'))

    # num_workers=2 carga imágenes en paralelo mientras entrena
    # pin_memory=True acelera la transferencia CPU→GPU
    train_loader = DataLoader(
        train_ds, batch_size=32, shuffle=True,
        num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=32, shuffle=False,
        num_workers=2, pin_memory=True
    )

    # ── Weighted loss para desbalance de clases ────────────────────
    # Si hay 6705 benignos y 1310 malignos, el peso del maligno
    # debe ser 6705/1310 ≈ 5.1 — así el modelo penaliza más
    # equivocarse en malignos que en benignos
    n_neg = (train_df['label'] == 0).sum()
    n_pos = (train_df['label'] == 1).sum()
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(device)
    print(f"\nPeso clase maligna: {pos_weight.item():.2f}x")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # ── Modelo ────────────────────────────────────────────────────
    model = SkinClassifier().to(device)

    # ── FASE 1: solo clasificador (5 epochs) ──────────────────────
    print("\n── Fase 1: entrenando clasificador (backbone congelado) ──")
    model.freeze_backbone()

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3
    )

    best_auc   = 0
    best_state = None

    for epoch in range(5):
        loss_tr = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        auc_val = run_epoch(model, val_loader,   None,      criterion, device, train=False)
        print(f"  Epoch {epoch+1}/5 — Loss: {loss_tr:.4f} | Val AUC: {auc_val:.4f}")

        if auc_val > best_auc:
            best_auc   = auc_val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # ── FASE 2: fine-tuning completo (10 epochs) ──────────────────
    print("\n── Fase 2: fine-tuning completo (backbone descongelado) ──")
    model.unfreeze_backbone()

    # lr muy pequeño para no destruir los pesos de ImageNet
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=10
    )
    # CosineAnnealingLR: reduce el lr siguiendo una curva coseno
    # → más suave que ReduceLROnPlateau para fine-tuning

    for epoch in range(10):
        loss_tr = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        auc_val = run_epoch(model, val_loader,   None,      criterion, device, train=False)
        scheduler.step()
        print(f"  Epoch {epoch+1}/10 — Loss: {loss_tr:.4f} | Val AUC: {auc_val:.4f}")

        if auc_val > best_auc:
            best_auc   = auc_val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # ── Guardar ───────────────────────────────────────────────────
    model.load_state_dict(best_state)
    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save(model.state_dict(), f"{MODELS_DIR}/skin_model.pt")
    joblib.dump({'auc': round(best_auc, 4)}, f"{MODELS_DIR}/metrics.pkl")

    print(f"\n✅ Modelo guardado — Mejor AUC: {best_auc:.4f}")
    return best_auc


def run_epoch(model, loader, optimizer, criterion, device, train=True):
    """
    Una época de entrenamiento o validación.
    Separado en función propia para no repetir código.

    En validación (train=False):
    - No calculamos gradientes (torch.no_grad) → más rápido y menos RAM
    - No llamamos optimizer.step() → los pesos no cambian
    - Devolvemos AUC en vez de loss — métrica más informativa
      para clasificación desbalanceada
    
    Por qué AUC y no accuracy:
    Con 90% de benignos, un modelo que siempre dice "benigno"
    tiene 90% de accuracy pero 0% de utilidad médica.
    AUC mide la capacidad de separar las clases
    independientemente del umbral.
    """
    model.train() if train else model.eval()

    total_loss = 0
    all_preds  = []
    all_labels = []

    ctx = torch.enable_grad() if train else torch.no_grad()

    with ctx:
        for imgs, labels in loader:
            imgs   = imgs.to(device)
            labels = labels.to(device)

            logits = model(imgs)
            loss   = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            probs = torch.sigmoid(logits).cpu().detach().numpy()
            all_preds.extend(probs)
            all_labels.extend(labels.cpu().numpy())

    if train:
        return total_loss / len(loader)
    else:
        try:
            return roc_auc_score(all_labels, all_preds)
        except:
            return 0.0


if __name__ == "__main__":
    auc = train_save()
    print(f"\nAUC final: {auc:.4f}")
    print("Un AUC de 0.85+ es excelente para este dataset")
    print("Un AUC de 0.75+ es competitivo para el hackathon")