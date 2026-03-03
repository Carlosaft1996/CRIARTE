# python c:\Users\Carlo\Desktop\CRIARTE\pose_reid_skeleton.py
# 1- webcam + YOLOv8-pose + reid vec skeleton / detección de poses
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from ultralytics import YOLO
import torch
import cv2
import time
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Usando dispositivo: {device}")

model = YOLO("yolov8n-pose.pt").to(device)

# Base de datos de personas con sus características de esqueleto
person_database = {}  # {person_id: skeleton_features}
next_person_id = 1
similarity_threshold = 0.75  # Umbral de similitud (0-1) - Bajado para ser más permisivo

def extract_skeleton_features(keypoints):
    """
    Extrae características únicas del esqueleto de una persona:
    - Proporciones entre diferentes partes del cuerpo
    - Longitudes relativas de brazos, piernas, torso
    
    keypoints: array de forma (17, 3) -> [x, y, confidence] para cada punto
    Puntos clave YOLO:
    0: nariz, 1-2: ojos, 3-4: orejas, 5-6: hombros, 
    7-8: codos, 9-10: muñecas, 11-12: caderas,
    13-14: rodillas, 15-16: tobillos
    """
    features = []
    
    # Verificar que tenemos suficientes puntos con confianza
    valid_points = keypoints[keypoints[:, 2] > 0.5]
    if len(valid_points) < 8:  # Necesitamos al menos 8 puntos
        return None
    
    def distance(p1, p2):
        """Distancia euclidiana entre dos puntos"""
        if keypoints[p1, 2] > 0.5 and keypoints[p2, 2] > 0.5:
            return np.sqrt((keypoints[p1, 0] - keypoints[p2, 0])**2 + 
                          (keypoints[p1, 1] - keypoints[p2, 1])**2)
        return None
    
    # 1. Longitud de brazos (hombro -> codo -> muñeca)
    left_arm_upper = distance(5, 7)   # hombro izq -> codo izq
    left_arm_lower = distance(7, 9)   # codo izq -> muñeca izq
    right_arm_upper = distance(6, 8)  # hombro der -> codo der
    right_arm_lower = distance(8, 10) # codo der -> muñeca der
    
    # 2. Longitud de piernas (cadera -> rodilla -> tobillo)
    left_leg_upper = distance(11, 13)  # cadera izq -> rodilla izq
    left_leg_lower = distance(13, 15)  # rodilla izq -> tobillo izq
    right_leg_upper = distance(12, 14) # cadera der -> rodilla der
    right_leg_lower = distance(14, 16) # rodilla der -> tobillo der
    
    # 3. Ancho de hombros
    shoulder_width = distance(5, 6)  # hombro izq -> hombro der
    
    # 4. Ancho de caderas
    hip_width = distance(11, 12)  # cadera izq -> cadera der
    
    # 5. Altura del torso
    torso_height_left = distance(5, 11)   # hombro izq -> cadera izq
    torso_height_right = distance(6, 12)  # hombro der -> cadera der
    
    # 6. Altura total aproximada (hombros -> tobillos)
    total_height_left = distance(5, 15) if distance(5, 15) else distance(6, 16)
    total_height_right = distance(6, 16) if distance(6, 16) else distance(5, 15)
    
    # Calcular proporciones relativas (invariantes a escala y distancia)
    distances = [left_arm_upper, left_arm_lower, right_arm_upper, right_arm_lower,
                 left_leg_upper, left_leg_lower, right_leg_upper, right_leg_lower,
                 shoulder_width, hip_width, torso_height_left, torso_height_right,
                 total_height_left, total_height_right]
    
    # Filtrar None
    valid_distances = [d for d in distances if d is not None]
    if len(valid_distances) < 6:
        return None
    
    # Normalizar por la altura total o ancho de hombros
    reference = max(valid_distances) if max(valid_distances) > 0 else 1.0
    
    # Crear vector de características normalizadas
    for d in distances:
        if d is not None:
            features.append(d / reference)
        else:
            features.append(0.0)
    
    # Añadir proporciones adicionales
    if shoulder_width and hip_width and shoulder_width > 0:
        features.append(hip_width / shoulder_width)  # Proporción cadera/hombro
    else:
        features.append(0.0)
    
    if left_arm_upper and left_leg_upper and left_leg_upper > 0:
        features.append(left_arm_upper / left_leg_upper)  # Proporción brazo/pierna
    else:
        features.append(0.0)
    
    return np.array(features)

def find_or_create_person_id(skeleton_features):
    """
    Busca si esta persona ya existe en la base de datos según su esqueleto
    """
    global next_person_id
    
    if skeleton_features is None:
        return None
    
    if len(person_database) == 0:
        # Primera persona
        person_database[next_person_id] = skeleton_features
        current_id = next_person_id
        next_person_id += 1
        return current_id
    
    # Comparar con personas existentes
    best_match_id = None
    best_similarity = 0
    
    for person_id, stored_features in person_database.items():
        # Calcular similitud de coseno
        similarity = cosine_similarity(
            skeleton_features.reshape(1, -1), 
            stored_features.reshape(1, -1)
        )[0][0]
        
        if similarity > best_similarity:
            best_similarity = similarity
            best_match_id = person_id
    
    # Si la similitud es alta, es la misma persona
    if best_similarity > similarity_threshold:
        # Actualizar features (promedio móvil)
        person_database[best_match_id] = (
            0.8 * person_database[best_match_id] + 0.2 * skeleton_features
        )
        return best_match_id
    else:
        # Persona nueva
        person_database[next_person_id] = skeleton_features
        current_id = next_person_id
        next_person_id += 1
        return current_id

cap = cv2.VideoCapture(0)
# Aumentar resolución de captura para una ventana más grande
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Crear ventana redimensionable y fijar tamaño inicial más grande
cv2.namedWindow('Skeleton-based Re-ID', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Skeleton-based Re-ID', 1280, 720)

fps_counter = 0
start_time = time.time()
fps = 0

# Diccionario temporal para tracking frame a frame
frame_to_persistent_id = {}

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No se pudo capturar frame")
            break

        # Detección con YOLO
        results = model.track(frame, persist=True, device=device, verbose=False)
        
        # Usar plot() de YOLO para dibujar esqueleto automáticamente
        annotated_frame = results[0].plot()
        
        # Mapeo de IDs persistentes
        persistent_ids_this_frame = {}
        
        # Procesar cada persona detectada
        if results[0].boxes is not None and results[0].keypoints is not None:
            boxes = results[0].boxes
            keypoints = results[0].keypoints
            
            for i, (box, kpts) in enumerate(zip(boxes, keypoints)):
                # Obtener coordenadas de la caja
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Obtener ID de tracking temporal de YOLO
                track_id = int(box.id[0]) if box.id is not None else i
                
                # Extraer keypoints (17 puntos x [x, y, conf])
                kpts_array = kpts.data[0].cpu().numpy()  # Shape: (17, 3)
                
                # Extraer características del esqueleto
                skeleton_features = extract_skeleton_features(kpts_array)
                
                # Encontrar o crear ID persistente basado en esqueleto
                persistent_id = find_or_create_person_id(skeleton_features)
                
                if persistent_id is not None:
                    # Mapear track_id temporal a persistent_id
                    frame_to_persistent_id[track_id] = persistent_id
                    persistent_ids_this_frame[persistent_id] = True
                    
                    # Sobrescribir el label con el ID persistente
                    label = f'ID: {persistent_id}'
                    # Dibujar label grande y visible todo en rojo
                    cv2.putText(annotated_frame, label, (x1, y1-15),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                    cv2.putText(annotated_frame, label, (x1, y1-15),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
        # Calcular FPS
        fps_counter += 1
        elapsed_time = time.time() - start_time
        if elapsed_time > 1.0:
            fps = fps_counter / elapsed_time
            fps_counter = 0
            start_time = time.time()
        
        # Mostrar información
        cv2.putText(annotated_frame, f'FPS: {fps:.2f}', (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f'Personas unicas: {len(person_database)}', (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(annotated_frame, f'Umbral similitud: {similarity_threshold}', (10, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow('Skeleton-based Re-ID', annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('+'):  # Aumentar umbral (más estricto)
            similarity_threshold = min(0.99, similarity_threshold + 0.02)
            print(f"Umbral: {similarity_threshold:.2f}")
        elif key == ord('-'):  # Disminuir umbral (más permisivo)
            similarity_threshold = max(0.70, similarity_threshold - 0.02)
            print(f"Umbral: {similarity_threshold:.2f}")
        elif key == ord('r'):  # Reset database
            person_database.clear()
            next_person_id = 1
            print("Base de datos reseteada")

except KeyboardInterrupt:
    print("\nInterrupción manual")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
finally:
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n=== ESTADÍSTICAS FINALES ===")
    print(f"FPS promedio: {fps:.2f}")
    print(f"Personas únicas detectadas: {len(person_database)}")
    print(f"IDs asignados: {list(person_database.keys())}")
