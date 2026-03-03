import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import models, transforms
from datasets import load_dataset
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# Cargar el dataset
print("Cargando dataset...")
ds = load_dataset("Bingsu/Human_Action_Recognition")

# Filtrar las etiquetas seleccionadas
selected_labels = [0, 1, 4, 7, 8, 11, 12, 13]
selected_label_names = ['calling', 'clapping', 'drinking', 'hugging', 'laughing', 'sitting', 'sleeping', 'texting']

# Filtrar el conjunto de entrenamiento
train_data = ds['train'].filter(lambda x: x['labels'] in selected_labels)

# Crear mapeo de etiquetas
label_mapping = {old: new for new, old in enumerate(selected_labels)}

print(f"Dataset filtrado: {len(train_data)} muestras")

# Dataset personalizado para PyTorch
class ActionDataset(Dataset):
    def __init__(self, dataset, label_mapping, transform=None):
        self.dataset = dataset
        self.label_mapping = label_mapping
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = item['image']
        label = self.label_mapping[item['labels']]

        if self.transform:
            image = self.transform(image)

        return image, label

# Transformaciones
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Crear dataset y dataloader
dataset = ActionDataset(train_data, label_mapping, transform)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

print(f"Datos de entrenamiento: {len(train_dataset)}")
print(f"Datos de validación: {len(val_dataset)}")

# Cargar MobileNetV2 pre-entrenado
model = models.mobilenet_v2(pretrained=True)

# Congelar las capas base
for param in model.parameters():
    param.requires_grad = False

# Modificar la capa final
num_classes = len(selected_labels)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

# Mover a GPU si está disponible
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Función de pérdida y optimizador
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

# Entrenamiento
num_epochs = 10
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

print("Iniciando entrenamiento...")
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / len(train_loader)
    train_acc = 100 * correct / total
    train_losses.append(train_loss)
    train_accuracies.append(train_acc)

    # Validación
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_loss = val_loss / len(val_loader)
    val_acc = 100 * correct / total
    val_losses.append(val_loss)
    val_accuracies.append(val_acc)

    print(f'Época {epoch+1}/{num_epochs}: '
          f'Pérdida Train: {train_loss:.4f}, Precisión Train: {train_acc:.2f}%, '
          f'Pérdida Val: {val_loss:.4f}, Precisión Val: {val_acc:.2f}%')

# Guardar el modelo
torch.save(model.state_dict(), 'mobilenetv2_action_classifier.pth')
print("Modelo guardado como 'mobilenetv2_action_classifier.pth'")

# Graficar resultados
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_accuracies, label='Entrenamiento')
plt.plot(val_accuracies, label='Validación')
plt.title('Precisión del modelo')
plt.xlabel('Época')
plt.ylabel('Precisión (%)')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_losses, label='Entrenamiento')
plt.plot(val_losses, label='Validación')
plt.title('Pérdida del modelo')
plt.xlabel('Época')
plt.ylabel('Pérdida')
plt.legend()

plt.show()

# Función para hacer predicciones
def predict_action(image_path_or_pil, model, device):
    model.eval()
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if isinstance(image_path_or_pil, str):
        image = Image.open(image_path_or_pil)
    else:
        image = image_path_or_pil

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
        confidence = torch.nn.functional.softmax(outputs, dim=1)[0][predicted].item()

    return selected_label_names[predicted.item()], confidence

# Ejemplo de predicción
sample_image = train_data[0]['image']
predicted_action, confidence = predict_action(sample_image, model, device)
print(f"Predicción: {predicted_action} (confianza: {confidence:.2f})")
print(f"Etiqueta real: {selected_label_names[label_mapping[train_data[0]['labels']]]}")

# Mostrar la imagen
plt.imshow(sample_image)
plt.title(f"Predicción: {predicted_action}")
plt.axis('off')
plt.show()

print("¡Fine-tuning completado!")