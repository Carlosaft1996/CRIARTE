#python c:\Users\Carlo\Desktop\CRIARTE\pose_detection_pose_heuristic.py
# A - webcam + YOLOv8-pose + skeleton heurística / de pie, acostada, sentada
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

model = YOLO("yolov8s-pose.pt").to(device)

if use_video:
    video_path = "data/Video Project3.mp4"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir el video {video_path}")
        exit(1)
    # Video writer setup
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_path = "data_procesed/posedetected.mp4"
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
    
    # Ângulo das pernas (aprox. se joelhos estiverem dobrados)
    leg_angle = "estendida"
    if has_knees and has_ankles:
        knee_to_hip = pts[13] - pts[11] if vis[11] else np.array([0, 0])
        knee_to_ankle = pts[15] - pts[13] if vis[13] and vis[15] else np.array([0, 0])
        if np.linalg.norm(knee_to_hip) > 0 and np.linalg.norm(knee_to_ankle) > 0:
            cos_angle = np.dot(knee_to_hip, knee_to_ankle) / (np.linalg.norm(knee_to_hip) * np.linalg.norm(knee_to_ankle))
            angle = np.arccos(np.clip(cos_angle, -1, 1)) * 180 / np.pi
            if angle < 150:  # Ângulo agudo indica dobrada
                leg_angle = "dobrada"
    
    # Orientação geral
    if has_nose:
        head_to_torso = pts[0] - shoulder_center
        orientation = "vertical" if abs(head_to_torso[1]) > abs(head_to_torso[0]) else "horizontal"
    else:
        orientation = "desconhecida"
    
    # Classificação heurística melhorada
    # Classificação heurística
    if orientation == "horizontal":
        return "Deitada"
    elif leg_angle == "dobrada":
        return "Sentada"
    elif leg_angle == "estendida":
        return "De pe"
    else:
        return "Desconhecida"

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
