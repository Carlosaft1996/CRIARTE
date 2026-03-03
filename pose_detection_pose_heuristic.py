#python c:\Users\Carlo\Desktop\CRIARTE\pose_detection_pose_heuristic.py
# A - webcam  video + YOLOv8-pose + skeleton heurística / de pie, acostada, sentada
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from ultralytics import YOLO
import torch
import cv2
import time
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"A usar dispositivo: {device}")

use_video = True  # Set to False to use webcam
show_debug = False  # Set to True to show angles and keypoints in console

model = YOLO("yolov8n-pose.pt").to(device)

if use_video:
    video_path = "data/VideoPoses.mp4" #Video Project.mp4
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir el video {video_path}")
        exit(1)
    # Video writer setup
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_path = "data/data_procesed/posedetectedheuristic.mp4"
    os.makedirs("data/data_procesed", exist_ok=True)
    out = cv2.VideoWriter(output_path, fourcc, fps_video, (1280, 720))
else:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280) #640
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720) #480

# Variáveis para calcular FPS
fps_counter = 0
start_time = time.time()
fps = 0

def classify_pose(keypoints):
    """
    Classifica a pose geral baseada em keypoints do YOLOv8-pose.
    Keypoints: [nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder,
                left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip,
                left_knee, right_knee, left_ankle, right_ankle]
    """
    conf_threshold = 0.5
    if keypoints.shape[0] < 17:
        return "Desconhecida"
    
    pts = keypoints[:, :2]
    vis = keypoints[:, 2] > conf_threshold
    
    # Verificar keypoints chave
    has_nose = vis[0]
    has_shoulders = vis[5] and vis[6]
    has_hips = vis[11] and vis[12]
    has_knees = vis[13] and vis[14]
    has_ankles = vis[15] and vis[16]
    
    if not (has_shoulders and has_hips):
        return "Desconhecida"
    
    # Calcular posições relativas
    shoulder_center = (pts[5] + pts[6]) / 2
    hip_center = (pts[11] + pts[12]) / 2
    knee_center = (pts[13] + pts[14]) / 2 if has_knees else hip_center
    
    # Altura relativa (dos ombros às ancas)
    torso_height = np.linalg.norm(shoulder_center - hip_center)
    
    # Ângulo das pernas - ángulo grande indica doblada (sentada), pequeño indica extendida (de pie)
    leg_angle = "estendida"
    angle_l = 180
    angle_r = 180
    if has_knees and has_ankles:
        # Pierna izquierda
        knee_to_hip_l = pts[13] - pts[11] if vis[11] and vis[13] else np.array([0, 0])
        knee_to_ankle_l = pts[15] - pts[13] if vis[13] and vis[15] else np.array([0, 0])
        angle_l = 180
        if np.linalg.norm(knee_to_hip_l) > 0 and np.linalg.norm(knee_to_ankle_l) > 0:
            cos_angle_l = np.dot(knee_to_hip_l, knee_to_ankle_l) / (np.linalg.norm(knee_to_hip_l) * np.linalg.norm(knee_to_ankle_l))
            angle_l = np.arccos(np.clip(cos_angle_l, -1, 1)) * 180 / np.pi
        
        # Pierna derecha
        knee_to_hip_r = pts[14] - pts[12] if vis[12] and vis[14] else np.array([0, 0])
        knee_to_ankle_r = pts[16] - pts[14] if vis[14] and vis[16] else np.array([0, 0])
        angle_r = 180
        if np.linalg.norm(knee_to_hip_r) > 0 and np.linalg.norm(knee_to_ankle_r) > 0:
            cos_angle_r = np.dot(knee_to_hip_r, knee_to_ankle_r) / (np.linalg.norm(knee_to_hip_r) * np.linalg.norm(knee_to_ankle_r))
            angle_r = np.arccos(np.clip(cos_angle_r, -1, 1)) * 180 / np.pi
        
        # Si alguna pierna tiene ángulo > 90, considerar doblada (sentada)
        if angle_l > 90 or angle_r > 90:
            leg_angle = "dobrada"
    else:
        leg_angle = "unknown"  # No se pueden detectar piernas completas
    
    # Orientação geral baseada no torso
    torso_vector = shoulder_center - hip_center
    orientation = "vertical" if abs(torso_vector[1]) > abs(torso_vector[0]) else "horizontal"
    
    # Classificação heurística melhorada
    if orientation == "horizontal":
        pose = "Deitada"
    elif leg_angle == "dobrada":
        pose = "Sentada"
    elif leg_angle == "estendida":
        pose = "De pe"
    else:
        pose = "Desconhecida"
    
    # Debug: imprimir ángulos para Sentada o De pe
    if show_debug and pose in ["Sentada", "De pe"]:
        print(f"Persona: {pose}, Orientacion: {orientation}, Angulos: L {angle_l:.1f}°, R {angle_r:.1f}°")
    
    return pose

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Não foi possível capturar frame")
            break

        # Redimensionar frame a 1280x720 para consistencia
        frame = cv2.resize(frame, (1280, 720))

        # Usar tracking em vez de deteção simples
        results = model.track(frame, persist=True, device=device, verbose=False)
        
        # Obter frame anotado
        annotated_frame = results[0].plot()
        
        # Classificar poses para cada deteção
        if results[0].keypoints is not None and results[0].boxes is not None:
            keypoints = results[0].keypoints.data.cpu().numpy()
            boxes = results[0].boxes.xyxy.cpu().numpy()
            for i, (kpts, box) in enumerate(zip(keypoints, boxes)):
                pose = classify_pose(kpts)
                x1, y1, x2, y2 = map(int, box)
                
                # Imprimir posiciones de keypoints para la primera persona (debug)
                if show_debug and i == 0:
                    names = ["nariz", "ojo_izq", "ojo_der", "oreja_izq", "oreja_der", "hombro_izq", "hombro_der",
                             "codo_izq", "codo_der", "muñeca_izq", "muñeca_der", "cadera_izq", "cadera_der",
                             "rodilla_izq", "rodilla_der", "tobillo_izq", "tobillo_der"]
                    keypoints_str = ", ".join([f"{names[j]} x={kpts[j][0]:.1f} y={kpts[j][1]:.1f}" for j in range(17) if kpts[j][2] > 0.5])
                    print(f"Persona {i+1}: {keypoints_str}")
                
                # Mostrar a classificação no frame
                label = f'{pose}'
                cv2.putText(annotated_frame, label, (x1, y1 - 35), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                print(f"Pessoa {i+1}: {pose}")
        
        # Calcular FPS
        fps_counter += 1
        elapsed_time = time.time() - start_time
        if elapsed_time > 1.0:  # Atualizar a cada segundo
            fps = fps_counter / elapsed_time
            fps_counter = 0
            start_time = time.time()
        
        # Mostrar FPS no frame
        cv2.putText(annotated_frame, f'FPS: {fps:.2f}', (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Redimensionar para visualización (1280x720)
        display_frame = cv2.resize(annotated_frame, (1280, 720))
        
        cv2.imshow('Deteção de Pose + Rastreamento', display_frame)
        
        if use_video:
            # Redimensionar para guardar en 1280x720
            save_frame = cv2.resize(annotated_frame, (1280, 720))
            out.write(save_frame)
            delay = int(1000 / fps_video) if fps_video > 0 else 30
            if cv2.waitKey(delay) & 0xFF == ord('q'):
                break
        else:
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

except KeyboardInterrupt:
    print("Interrupção manual")
except Exception as e:
    print(f"Erro: {e}")
finally:
    cap.release()
    if use_video:
        out.release()
    cv2.destroyAllWindows()
    print(f"FPS médio final: {fps:.2f}")
