#python c:\Users\Carlo\Desktop\CRIARTE\pose_detection_pose.py
# B - webcam + YOLOv8-pose + fine tuned CNN clasificación de acciones 
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from ultralytics import YOLO
import torch
import cv2
import time
import numpy as np
from torchvision import models, transforms
from PIL import Image

# Configuración: True para usar video, False para cámara
use_video = True  # Cambia a True para procesar video
video_path = r"C:\Users\Carlo\Desktop\CRIARTE\data\CNN.mp4"
output_dir = r"C:\Users\Carlo\Desktop\CRIARTE\data\data_procesed"

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Usando dispositivo: {device}")

# Cargar modelo YOLOv8-pose
pose_model = YOLO("yolov8n-pose.pt").to(device)

# Cargar modelo de clasificación de acciones
action_model = models.mobilenet_v2()
action_model.classifier[1] = torch.nn.Linear(action_model.classifier[1].in_features, 8)
action_model.load_state_dict(torch.load('mobilenetv2_action_classifier.pth', map_location=device))
action_model = action_model.to(device)
action_model.eval()

# Labels de acciones
action_labels = ['calling', 'clapping', 'drinking', 'hugging', 'Unknown', 'sitting', 'sleeping', 'texting']

# Transformaciones para el modelo de acciones
action_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Configurar captura de video o cámara
if use_video:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir el video {video_path}")
        exit(1)
    # Obtener propiedades del video
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    output_path = os.path.join(output_dir, "output.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    # Crear ventana para mostrar el video en tiempo real
    cv2.namedWindow('Pose Detection + Action Classification', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Pose Detection + Action Classification', frame_width, frame_height)
    show_window = True
    print(f"Procesando video: {video_path}")
    print(f"Guardando resultado en: {output_path}")
else:
    cap = cv2.VideoCapture(0)
    # Aumentar resolución de captura para una ventana más grande
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    # Crear ventana redimensionable y fijar tamaño inicial más grande
    cv2.namedWindow('Pose Detection + Action Classification', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Pose Detection + Action Classification', 1280, 720)
    out = None
    show_window = True
    print("Usando cámara")

# Variables para calcular FPS
fps_counter = 0
start_time = time.time()
fps = 0

def classify_action(image_crop):
    """
    Clasifica la acción usando el modelo fine-tuned.
    image_crop: numpy array de la imagen cortada (BGR)
    """
    # Convertir a PIL Image
    pil_image = Image.fromarray(cv2.cvtColor(image_crop, cv2.COLOR_BGR2RGB))
    
    # Aplicar transformaciones
    input_tensor = action_transform(pil_image).unsqueeze(0).to(device)
    
    # Predicción
    with torch.no_grad():
        outputs = action_model(input_tensor)
        _, predicted = torch.max(outputs, 1)
        confidence = torch.nn.functional.softmax(outputs, dim=1)[0][predicted].item()
    
    return action_labels[predicted.item()], confidence

def classify_pose(keypoints):
    """
    Clasifica la pose general basada en keypoints de YOLOv8-pose.
    Keypoints: [nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder,
                left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip,
                left_knee, right_knee, left_ankle, right_ankle]
    """
    conf_threshold = 0.5
    if keypoints.shape[0] < 17:
        return "Desconocida"
    
    pts = keypoints[:, :2]
    vis = keypoints[:, 2] > conf_threshold
    
    # Verificar keypoints clave
    has_nose = vis[0]
    has_shoulders = vis[5] and vis[6]
    has_hips = vis[11] and vis[12]
    has_knees = vis[13] and vis[14]
    has_ankles = vis[15] and vis[16]
    
    if not (has_shoulders and has_hips):
        return "Desconocida"
    
    # Calcular posiciones relativas
    shoulder_center = (pts[5] + pts[6]) / 2
    hip_center = (pts[11] + pts[12]) / 2
    knee_center = (pts[13] + pts[14]) / 2 if has_knees else hip_center
    
    # Altura relativa (de hombros a caderas)
    torso_height = np.linalg.norm(shoulder_center - hip_center)
    
    # Ángulo de piernas (aprox. si rodillas están dobladas)
    leg_angle = "extendida"
    if has_knees and has_ankles:
        knee_to_hip = pts[13] - pts[11] if vis[11] else np.array([0, 0])
        knee_to_ankle = pts[15] - pts[13] if vis[13] and vis[15] else np.array([0, 0])
        if np.linalg.norm(knee_to_hip) > 0 and np.linalg.norm(knee_to_ankle) > 0:
            cos_angle = np.dot(knee_to_hip, knee_to_ankle) / (np.linalg.norm(knee_to_hip) * np.linalg.norm(knee_to_ankle))
            angle = np.arccos(np.clip(cos_angle, -1, 1)) * 180 / np.pi
            if angle < 120:  # Ángulo agudo indica doblada
                leg_angle = "doblada"
    
    # Orientación general
    if has_nose:
        head_to_torso = pts[0] - shoulder_center
        orientation = "vertical" if abs(head_to_torso[1]) > abs(head_to_torso[0]) else "horizontal"
    else:
        orientation = "desconocida"
    
    # Clasificación heurística
    if orientation == "horizontal":
        return "Acostada"
    elif leg_angle == "doblada" and torso_height < 50:  # Umbral arbitrario, ajustar según resolución
        return "Sentada"
    elif leg_angle == "extendida" and torso_height > 100:
        return "De pie"
    else:
        return "De pie"  # Default

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No se pudo capturar frame")
            break

        # Usar tracking en lugar de detección simple
        results = pose_model.track(frame, persist=True, device=device, verbose=False)
        
        # Obtener frame anotado
        annotated_frame = results[0].plot()
        
        # Clasificar acciones para cada detección
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()  # Bounding boxes
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                
                # Cortar la imagen de la persona
                person_crop = frame[y1:y2, x1:x2]
                
                if person_crop.size > 0:  # Verificar que el crop no esté vacío
                    action, confidence = classify_action(person_crop)
                    
                    # Mostrar la clasificación en el frame
                    label = f'{action}: {confidence:.2f}'
                    cv2.putText(annotated_frame, label, (x1, y1 + 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    
                    print(f"Persona {i+1}: {action} (conf: {confidence:.2f})")
        
        # Guardar frame si se está grabando (después de agregar las etiquetas)
        if out is not None:
            out.write(annotated_frame)
        
        if show_window:
            # Calcular FPS
            fps_counter += 1
            elapsed_time = time.time() - start_time
            if elapsed_time > 1.0:  # Actualizar cada segundo
                fps = fps_counter / elapsed_time
                fps_counter = 0
                start_time = time.time()
            
            # Mostrar FPS en el frame
            cv2.putText(annotated_frame, f'FPS: {fps:.2f}', (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow('Pose Detection + Action Classification', annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

except KeyboardInterrupt:
    print("Interrupción manual")
except Exception as e:
    print(f"Error: {e}")
finally:
    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()
    print(f"FPS promedio final: {fps:.2f}")
