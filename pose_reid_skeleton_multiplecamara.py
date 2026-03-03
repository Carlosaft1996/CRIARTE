"""
Pose Re-ID Skeleton-based Multi-Camera Video Processor

Este script procesa múltiples videos simultáneamente, cada uno representando una cámara diferente.
Asigna IDs locales por cámara y unifica en IDs globales comparando embeddings entre cámaras.

Flujo principal:
1. Detección de poses en cada cámara.
2. Extracción de features (ReID o esqueleto) por cámara.
3. Asignación de IDs locales por cámara.
4. Unificación global: Comparar embeddings entre cámaras, agrupar por similitud.
5. Crear diccionario global_id ↔ (camara, id_local).
6. Guardado de videos anotados con IDs globales.

Uso: python pose_reid_skeleton_multiplecamara.py --video-dir data/sample_video --use-reid
"""

import os
import sys
import time
import argparse
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import DBSCAN
from collections import deque, defaultdict
from typing import Optional, List, Dict, Tuple
import scipy.optimize
import threading

# Configuración para evitar conflictos con MKL/OpenMP
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# Constantes por defecto
DEFAULT_SIM_THRESHOLD = 0.75
DEFAULT_IOU_THRESHOLD = 0.95
DEFAULT_MAX_AGE = 1
DEFAULT_FEATURE_HISTORY = 10
DEFAULT_CONF = 0.40
DEFAULT_SCALE = 1.0
DEFAULT_REID_THRESHOLD = 0.7
DEFAULT_REAPPEAR_THRESHOLD = 0.6
DEFAULT_CLUSTER_EPS = 0.05  # Aún más estricto
DEFAULT_CLUSTER_MIN_SAMPLES = 3  # Requiere más muestras para agrupar

class PersonDatabase:
    """
    Clase para manejar la base de datos de personas por cámara.
    """
    def __init__(self):
        self.db = {}
        self.next_id = 1

    def add_person(self, features, bbox, frame_index, feature_history):
        pid = self.next_id
        self.next_id += 1
        hist = deque([features.copy()], maxlen=feature_history) if features is not None else deque(maxlen=feature_history)
        self.db[pid] = {
            'feat': features.copy() if features is not None else None,
            'hist': hist,
            'bbox': bbox,
            'last_seen': frame_index,
            'misses': 0
        }
        return pid

    def update_person(self, pid, features, bbox, frame_index):
        if pid not in self.db:
            return
        if features is not None:
            self.db[pid]['hist'].append(features.copy())
            avg = np.mean(np.stack(self.db[pid]['hist'], axis=0), axis=0)
            n = np.linalg.norm(avg)
            self.db[pid]['feat'] = (avg / n) if n > 1e-6 else avg
        self.db[pid]['bbox'] = bbox
        self.db[pid]['last_seen'] = frame_index
        self.db[pid]['misses'] = 0

    def get_recent_ids(self, frame_index, max_age):
        return [pid for pid in self.db.keys() if (frame_index - self.db[pid]['last_seen']) <= max_age and self.db[pid]['bbox'] is not None]

    def increment_misses(self, frame_index):
        for pid in list(self.db.keys()):
            if (frame_index - self.db[pid]['last_seen']) >= 0:
                self.db[pid]['misses'] = self.db[pid].get('misses', 0) + 1

    def clear(self):
        self.db.clear()
        self.next_id = 1

    def __len__(self):
        return len(self.db)

    def keys(self):
        return self.db.keys()

    def __getitem__(self, key):
        return self.db[key]

    def __contains__(self, key):
        return key in self.db

def parse_args():
    parser = argparse.ArgumentParser(description='Pose Re-ID skeleton multi-cámara')
    parser.add_argument('--video-dir', type=str, default='data/sample_video', help='Directorio con videos de cámaras (ej: data/sample_video)')
    parser.add_argument('--model', type=str, default='yolov8n-pose.pt', help='Modelo YOLOv8 pose (.pt)')
    parser.add_argument('--device', type=str, default=None, help='Dispositivo torch: cuda, cuda:0, cpu')
    parser.add_argument('--sim-threshold', type=float, default=DEFAULT_SIM_THRESHOLD, help='Umbral de similitud (0-1)')
    parser.add_argument('--iou-threshold', type=float, default=DEFAULT_IOU_THRESHOLD, help='Umbral IoU para emparejar con historial reciente')
    parser.add_argument('--max-age', type=int, default=DEFAULT_MAX_AGE, help='Cuadros max sin ver una persona para usar IoU')
    parser.add_argument('--feature-history', type=int, default=DEFAULT_FEATURE_HISTORY, help='Longitud del historial para promediar el descriptor')
    parser.add_argument('--conf', type=float, default=DEFAULT_CONF, help='Confianza minima deteccion YOLO')
    parser.add_argument('--resize-width', type=int, default=0, help='Redimensionar ancho (0 = mantener)')
    parser.add_argument('--resize-height', type=int, default=0, help='Redimensionar alto (0 = mantener)')
    parser.add_argument('--skip', type=int, default=0, help='Saltar N frames entre inferencias (0 = ninguno)')
    parser.add_argument('--output-dir', type=str, default='', help='Directorio de salida para videos procesados')
    parser.add_argument('--codec', type=str, default='mp4v', help='FourCC para VideoWriter')
    parser.add_argument('--no-display', action='store_true', help='No mostrar ventanas, solo guardar videos')
    parser.add_argument('--scale', type=float, default=DEFAULT_SCALE, help='Factor de escala para reducir tamaño')
    parser.add_argument('--use-reid', action='store_true', help='Usar modelo ReID para embeddings')
    parser.add_argument('--reid-model', type=str, default='osnet_x0_25', help='Nombre del modelo ReID')
    parser.add_argument('--reid-size', type=int, default=256, help='Tamaño de resize para crop ReID')
    parser.add_argument('--reid-threshold', type=float, default=DEFAULT_REID_THRESHOLD, help='Umbral similitud ReID')
    parser.add_argument('--reappear-threshold', type=float, default=DEFAULT_REAPPEAR_THRESHOLD, help='Umbral para reapariciones')
    parser.add_argument('--no-iou', action='store_true', help='Desactivar asignación por IoU')
    parser.add_argument('--cluster-eps', type=float, default=DEFAULT_CLUSTER_EPS, help='EPS para DBSCAN clustering global')
    parser.add_argument('--cluster-min-samples', type=int, default=DEFAULT_CLUSTER_MIN_SAMPLES, help='Min samples para DBSCAN')
    return parser.parse_args()

def extract_skeleton_features(keypoints: np.ndarray):
    """
    Extrae un descriptor de características basado en keypoints del esqueleto.

    Normaliza por escala y orientación para robustez. Incluye longitudes de huesos,
    ángulos articulares y otras métricas.

    Args:
        keypoints (np.ndarray): Array de keypoints (17, 3) con x, y, conf.

    Returns:
        np.ndarray or None: Vector de características normalizado, o None si falla.
    """
    conf_thr = 0.5
    if keypoints is None or keypoints.shape[0] < 17:
        return None

    pts = keypoints[:, :2].astype(np.float32)
    vis = keypoints[:, 2] > conf_thr

    # Selecciona raíz (pelvis) y escala (ancho hombros/ caderas / torso)
    def have(i):
        return bool(vis[i])

    def dist(a, b):
        if have(a) and have(b):
            v = pts[a] - pts[b]
            return float(np.hypot(v[0], v[1]))
        return None

    # Raíz: centro de caderas si disponible, si no centro de hombros, si no nariz
    root = None
    if have(11) and have(12):
        root = (pts[11] + pts[12]) / 2.0
    elif have(5) and have(6):
        root = (pts[5] + pts[6]) / 2.0
    elif have(0):
        root = pts[0]
    else:
        return None

    # Escala preferente: ancho de hombros, luego caderas, luego altura torso
    scale_candidates = []
    d_sh = dist(5, 6)
    d_hip = dist(11, 12)
    if d_sh: scale_candidates.append(d_sh)
    if d_hip: scale_candidates.append(d_hip)
    if have(5) and have(11):
        scale_candidates.append(dist(5, 11))
    if have(6) and have(12):
        scale_candidates.append(dist(6, 12))
    scale = None
    if len(scale_candidates) > 0:
        scale = float(np.median([s for s in scale_candidates if s is not None and s > 1e-3]))
    if not scale or scale <= 1e-3:
        # Fallback: max distancia válida
        dists = [dist(i, j) for i in range(17) for j in range(i + 1, 17)]
        dists = [d for d in dists if d is not None]
        if len(dists) == 0:
            return None
        scale = max(dists)
    if scale <= 1e-3:
        return None

    # Coordenadas normalizadas centradas en raíz
    norm = np.zeros((17, 2), dtype=np.float32)
    for i in range(17):
        if vis[i]:
            norm[i] = (pts[i] - root) / scale
        else:
            norm[i] = 0.0

    # Longitudes óseas normalizadas
    bones = [
        (5, 7), (7, 9),   # brazo izq
        (6, 8), (8, 10),  # brazo der
        (11, 13), (13, 15),  # pierna izq
        (12, 14), (14, 16),  # pierna der
        (5, 6), (11, 12),    # hombros, caderas
        (5, 11), (6, 12)     # torso
    ]
    bone_lengths = []
    for a, b in bones:
        d = dist(a, b)
        bone_lengths.append((d / scale) if d else 0.0)

    # Ángulos en articulaciones principales (codo, rodilla, hombro, cadera)
    def angle_at(a, b, c):
        # ángulo en b formado por a-b-c (usa coords normalizadas)
        va = norm[a] - norm[b]
        vc = norm[c] - norm[b]
        na = np.linalg.norm(va)
        nc = np.linalg.norm(vc)
        if na < 1e-6 or nc < 1e-6:
            return 0.0, 1.0  # cos=1, sin=0 (neutral)
        va /= na; vc /= nc
        cos_t = float(np.clip(np.dot(va, vc), -1.0, 1.0))
        # Para continuidad añade sin con signo usando producto cruzado 2D
        sin_t = float(np.clip(va[0] * vc[1] - va[1] * vc[0], -1.0, 1.0))
        return cos_t, sin_t

    angle_triplets = [
        (5, 7, 9), (6, 8, 10),    # codos
        (11, 13, 15), (12, 14, 16),  # rodillas
        (11, 5, 7), (12, 6, 8),    # hombros con torso
        (5, 11, 13), (6, 12, 14)   # caderas con piernas
    ]
    angle_feats = []
    for a, b, c in angle_triplets:
        cos_t, sin_t = angle_at(a, b, c)
        angle_feats += [cos_t, sin_t]

    # Orientación del tronco (vector hombros) en cos/sin
    orient_cos, orient_sin = 1.0, 0.0
    if have(5) and have(6):
        v = norm[6] - norm[5]
        ang = np.arctan2(v[1], v[0])
        orient_cos = float(np.cos(ang))
        orient_sin = float(np.sin(ang))

    # Visibilidad: proporción de puntos visibles
    vis_ratio = float(np.mean(vis.astype(np.float32)))

    feat = np.array(bone_lengths + angle_feats + [orient_cos, orient_sin, vis_ratio], dtype=np.float32)
    # Normaliza vector final para estabilizar la similitud coseno
    n = np.linalg.norm(feat)
    if n > 1e-6:
        feat = feat / n
    return feat


def iou_xyxy(a, b):
    """
    Calcula el Intersection over Union (IoU) entre dos cajas delimitadoras.

    Args:
        a, b: Tuplas (x1, y1, x2, y2) de las cajas.

    Returns:
        float: Valor IoU entre 0 y 1.
    """
    xa1, ya1, xa2, ya2 = a
    xb1, yb1, xb2, yb2 = b
    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)
    iw = max(0, inter_x2 - inter_x1)
    ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, xa2 - xa1) * max(0, ya2 - ya1)
    area_b = max(0, xb2 - xb1) * max(0, yb2 - yb1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def assign_ids_greedy(det_features, det_boxes, person_db, similarity_threshold: float, iou_threshold: float, frame_index: int, max_age: int, feature_history: int, reappear_threshold: float = 0.6, counters: dict = None, use_iou: bool = True):
    """
    Asigna IDs a detecciones usando un algoritmo greedy con etapas:
    1. IoU (opcional): Matching por proximidad espacial.
    2. Similitud: Matching por embeddings (ReID o esqueleto).
    3. Reaparición: Reasignación de IDs viejos con umbral bajo.

    Args:
        det_features: Lista de vectores de características por detección.
        det_boxes: Lista de cajas (x1,y1,x2,y2) por detección.
        person_db: Instancia de PersonDatabase.
        similarity_threshold: Umbral para matching por similitud.
        iou_threshold: Umbral para IoU.
        frame_index: Índice del frame actual.
        max_age: Máx frames para considerar IoU.
        feature_history: Longitud del historial de features.
        reappear_threshold: Umbral para reapariciones.
        counters: Diccionario para contar asignaciones.
        use_iou: Si usar IoU o no.

    Returns:
        list: Lista de IDs asignados por detección.
    """
    if counters is None:
        counters = {}
    counters.setdefault('iou_assignments', 0)
    counters.setdefault('sim_assignments', 0)
    counters.setdefault('reappear_assignments', 0)
    assigned = [None] * len(det_features)
    existing_ids = list(person_db.keys())

    used_dets = set()
    used_ids = set()

    if use_iou:
        # 1) Intento por IoU con historiales recientes
        recent_ids = person_db.get_recent_ids(frame_index, max_age)
        iou_pairs = []  # (sim, det_i, pid)
        for i, box in enumerate(det_boxes):
            if box is None:
                continue
            for pid in recent_ids:
                iou = iou_xyxy(box, person_db[pid]['bbox'])
                if iou >= iou_threshold:
                    iou_pairs.append((iou, i, pid))
        iou_pairs.sort(key=lambda x: x[0], reverse=True)
        for iou, det_i, pid in iou_pairs:
            if det_i in used_dets or pid in used_ids:
                continue
            assigned[det_i] = pid
            used_dets.add(det_i)
            used_ids.add(pid)
            counters['iou_assignments'] += 1

    # 2) Emparejamiento por descriptor (coseno) para los que quedaron usando asignación óptima
    unmatched_dets = [i for i in range(len(det_features)) if i not in used_dets and det_features[i] is not None]
    available_ids = [pid for pid in existing_ids if pid not in used_ids]
    if unmatched_dets and available_ids:
        # Crear matriz de costo
        cost_matrix = np.full((len(unmatched_dets), len(available_ids)), np.inf)
        det_to_idx = {det: idx for idx, det in enumerate(unmatched_dets)}
        id_to_idx = {pid: idx for idx, pid in enumerate(available_ids)}
        for i, feat in enumerate(det_features):
            if i not in unmatched_dets or feat is None:
                continue
            for pid in available_ids:
                ref = person_db[pid]['feat']
                sim = float(cosine_similarity(feat.reshape(1, -1), ref.reshape(1, -1))[0][0])
                if sim >= similarity_threshold:
                    cost_matrix[det_to_idx[i], id_to_idx[pid]] = -sim  # negativo para minimización
        # Resolver asignación óptima
        if np.any(np.isfinite(cost_matrix)):
            try:
                row_ind, col_ind = scipy.optimize.linear_sum_assignment(cost_matrix)
                for r, c in zip(row_ind, col_ind):
                    if cost_matrix[r, c] != np.inf:
                        det_i = unmatched_dets[r]
                        pid = available_ids[c]
                        assigned[det_i] = pid
                        used_dets.add(det_i)
                        used_ids.add(pid)
                        counters['sim_assignments'] += 1
            except ValueError:
                # Si la matriz es infeasible (ej. filas sin matches), saltar asignación
                pass

    # 2.5) Etapa de reaparición: emparejar con IDs viejos usando similitud alta
    reappear_pairs = []
    for i, feat in enumerate(det_features):
        if assigned[i] is not None or feat is None:
            continue
        for pid in existing_ids:
            if pid in used_ids:
                continue
            ref = person_db[pid]['feat']
            sim = float(cosine_similarity(feat.reshape(1, -1), ref.reshape(1, -1))[0][0])
            if sim >= reappear_threshold:
                reappear_pairs.append((sim, i, pid))
    reappear_pairs.sort(key=lambda x: x[0], reverse=True)
    for sim, det_i, pid in reappear_pairs:
        if assigned[det_i] is not None or pid in used_ids:
            continue
        assigned[det_i] = pid
        used_ids.add(pid)
        counters['reappear_assignments'] += 1

    # 3) Actualiza tracks emparejados
    for i, pid in enumerate(assigned):
        if pid is None:
            continue
        feat = det_features[i]
        box = det_boxes[i]
        person_db.update_person(pid, feat, box, frame_index)

    # 4) Crea nuevos IDs para detecciones no emparejadas con descriptor válido
    for i, feat in enumerate(det_features):
        if assigned[i] is None and feat is not None:
            box = det_boxes[i]
            pid = person_db.add_person(feat, box, frame_index, feature_history)
            assigned[i] = pid

    # 5) Incrementa misses para no emparejados (opcional limpieza futura)
    person_db.increment_misses(frame_index)

    return assigned


def setup_reid_model(model_name: str, device: str):
    try:
        import torchreid
    except Exception:
        return None
    model = torchreid.models.build_model(name=model_name, num_classes=1000, pretrained=True)
    model.eval().to(device)
    return model


def compute_reid_embedding(img_bgr: np.ndarray, reid_model, device: str, size: int) -> Optional[np.ndarray]:
    try:
        import torch
        from torchvision import transforms
    except Exception:
        return None
    if img_bgr is None or img_bgr.size == 0 or reid_model is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    # Resize cuadrado con pad
    h, w = img_rgb.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    img_res = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    top = (size - nh) // 2
    bottom = size - nh - top
    left = (size - nw) // 2
    right = size - nw - left
    img_sq = cv2.copyMakeBorder(img_res, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    with torch.no_grad():
        tensor = tfm(img_sq).unsqueeze(0).to(device)
        feat = reid_model(tensor)
        if isinstance(feat, (list, tuple)):
            feat = feat[0]
        vec = feat.squeeze().detach().cpu().numpy().astype(np.float32)
        n = np.linalg.norm(vec)
        if n > 1e-6:
            vec = vec / n
        return vec
    return None


def initialize_models(args):
    device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Usando dispositivo: {device}')
    model = YOLO(args.model).to(device)
    reid_model = None
    if args.use_reid:
        try:
            reid_model = setup_reid_model(args.reid_model, device)
        except Exception as e:
            reid_model = None
            print(f'Error cargando ReID: {e}')
        if reid_model is None:
            print('Aviso: torchreid no disponible. Usaré descriptor esqueleto.')
            args.use_reid = False
        else:
            print(f'ReID activado: {args.reid_model}')
    return model, reid_model, device

def load_video_paths(video_dir: str) -> List[str]:
    if not os.path.exists(video_dir):
        raise ValueError(f'No existe el directorio: {video_dir}')
    video_paths = [os.path.join(video_dir, f) for f in os.listdir(video_dir) if f.endswith(('.mp4', '.avi', '.mov'))]
    video_paths.sort()  # Ordenar para consistencia
    if len(video_paths) == 0:
        raise ValueError(f'No se encontraron videos en {video_dir}')
    print(f'Encontrados {len(video_paths)} videos: {[os.path.basename(p) for p in video_paths]}')
    return video_paths

def setup_video_ios(args, video_paths: List[str]) -> List[Tuple]:
    ios = []
    for i, video_path in enumerate(video_paths):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f'No se pudo abrir el video: {video_path}')
        if args.resize_width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.resize_width)
        if args.resize_height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.resize_height)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        out_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        out_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if args.resize_width > 0:
            out_width = args.resize_width
        if args.resize_height > 0:
            out_height = args.resize_height
        elif args.scale != 1.0:
            out_width = max(1, int(out_width * args.scale))
            out_height = max(1, int(out_height * args.scale))
        processed_dir = args.output_dir or os.path.join(os.path.dirname(video_path), 'data_procesed')
        os.makedirs(processed_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(processed_dir, f"{base_name}_reid_global.mp4")
        fourcc = cv2.VideoWriter_fourcc(*args.codec)
        writer = cv2.VideoWriter(output_path, fourcc, fps_in, (out_width, out_height))
        if not writer.isOpened():
            raise ValueError(f'No se pudo abrir writer para {output_path}')
        ios.append((cap, writer, out_width, out_height, fps_in, output_path))
    return ios

def process_frame_for_camera(frame, model, reid_model, args, person_db, frame_index, counters, out_width, out_height, cam_idx):
    results = model.predict(frame, device=model.device, verbose=False, conf=args.conf)
    if not results:
        return cv2.resize(frame, (out_width, out_height), interpolation=cv2.INTER_AREA), []

    annotated_frame = results[0].plot()
    orig_h, orig_w = annotated_frame.shape[:2]
    scale_x = out_width / float(orig_w) if orig_w > 0 else 1.0
    scale_y = out_height / float(orig_h) if orig_h > 0 else 1.0
    if (annotated_frame.shape[1] != out_width) or (annotated_frame.shape[0] != out_height):
        annotated_frame = cv2.resize(annotated_frame, (out_width, out_height), interpolation=cv2.INTER_AREA)

    detections = []
    if results[0].boxes is not None and results[0].keypoints is not None:
        boxes = results[0].boxes
        kpts_all = results[0].keypoints
        n = len(boxes)
        det_features = []
        det_xy = []
        det_boxes = []
        for i in range(n):
            conf = float(boxes.conf[i]) if boxes.conf is not None else 1.0
            if conf < args.conf:
                det_features.append(None)
                det_xy.append((0, 0))
                det_boxes.append(None)
                continue
            x1, y1, x2, y2 = map(int, boxes.xyxy[i].cpu().numpy())
            kpts_array = kpts_all.data[i].cpu().numpy()
            features = None
            if args.use_reid:
                x1c = max(0, x1); y1c = max(0, y1)
                x2c = min(frame.shape[1], x2); y2c = min(frame.shape[0], y2)
                crop = frame[y1c:y2c, x1c:x2c]
                features = compute_reid_embedding(crop, reid_model, model.device, args.reid_size)
                if features is not None:
                    counters['reid_detections'] += 1
            if features is None:
                features = extract_skeleton_features(kpts_array)
                if features is not None:
                    counters['skeleton_detections'] += 1
            det_features.append(features)
            det_xy.append((x1, y1))
            det_boxes.append((x1, y1, x2, y2))

        assigned_ids = assign_ids_greedy(
            det_features=det_features,
            det_boxes=det_boxes,
            person_db=person_db,
            similarity_threshold=(args.reid_threshold if args.use_reid else args.sim_threshold),
            iou_threshold=args.iou_threshold,
            frame_index=frame_index,
            max_age=args.max_age,
            feature_history=args.feature_history,
            reappear_threshold=args.reappear_threshold,
            counters=counters,
            use_iou=not args.no_iou,
        )

        for i in range(n):
            pid = assigned_ids[i]
            if pid is None:
                continue
            x1, y1 = det_xy[i]
            label = f'ID: {pid}'
            sx1 = int(x1 * scale_x)
            sy1 = int(y1 * scale_y)
            y_text = max(0, sy1 - int(20 * scale_y))
            cv2.putText(annotated_frame, label, (sx1, y_text), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
            cv2.putText(annotated_frame, label, (sx1, y_text), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
            detections.append((pid, features if features is not None else None))

    return annotated_frame, detections

def collect_global_embeddings(person_dbs: List[PersonDatabase]) -> List[Tuple[int, int, np.ndarray]]:
    all_embeddings = []
    for cam_idx, db in enumerate(person_dbs):
        for local_id in db.keys():
            feat = db[local_id]['feat']
            if feat is not None:
                all_embeddings.append((cam_idx, local_id, feat))
    return all_embeddings

def compute_global_similarity_matrix(embeddings: List[Tuple[int, int, np.ndarray]]) -> np.ndarray:
    n = len(embeddings)
    if n == 0:
        return np.array([])
    feats = np.array([emb[2] for emb in embeddings])
    sim_matrix = cosine_similarity(feats)
    return sim_matrix

def cluster_global_ids(embeddings: List[Tuple[int, int, np.ndarray]], sim_matrix: np.ndarray, eps: float, min_samples: int) -> Dict[Tuple[int, int], int]:
    if len(embeddings) == 0:
        return {}
    # Usar DBSCAN con distancia = 1 - similitud
    dist_matrix = np.clip(1 - sim_matrix, 0, None)
    clustering = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed').fit(dist_matrix)
    labels = clustering.labels_
    global_id_map = {}
    for idx, (cam, local_id, _) in enumerate(embeddings):
        global_id = labels[idx] if labels[idx] != -1 else idx  # -1 es ruido, asignar único
        global_id_map[(cam, local_id)] = global_id
    return global_id_map

def update_frames_with_global_ids(video_ios: List[Tuple], person_dbs: List[PersonDatabase], global_id_map: Dict[Tuple[int, int], int], args, model, reid_model):
    print("Actualizando videos con IDs globales...")
    # Re-procesar cada video para re-anotar con IDs globales
    for cam_idx, (cap, writer, out_width, out_height, fps_in, output_path) in enumerate(video_ios):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset para re-leer
        frame_index = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_index += 1
            if args.skip > 0 and (frame_index % (args.skip + 1)) != 1:
                continue
            
            # Re-detectar y anotar con global IDs
            results = model.predict(frame, device=model.device, verbose=False, conf=args.conf)
            if results and results[0].boxes is not None and results[0].keypoints is not None:
                annotated_frame = results[0].plot()
                orig_h, orig_w = annotated_frame.shape[:2]
                scale_x = out_width / float(orig_w) if orig_w > 0 else 1.0
                scale_y = out_height / float(orig_h) if orig_h > 0 else 1.0
                if annotated_frame.shape[1] != out_width or annotated_frame.shape[0] != out_height:
                    annotated_frame = cv2.resize(annotated_frame, (out_width, out_height), interpolation=cv2.INTER_AREA)
                
                boxes = results[0].boxes
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = map(int, boxes[i].xyxy[0].cpu().numpy())
                    # Asumir local_id = i + 1 (simplificado, asume orden consistente)
                    local_id = i + 1
                    global_id = global_id_map.get((cam_idx, local_id), local_id)  # Usa global si existe, sino local
                    label = f'Global ID: {global_id}'
                    sx1 = int(x1 * scale_x)
                    sy1 = int(y1 * scale_y)
                    y_text = max(0, sy1 - int(20 * scale_y))
                    cv2.putText(annotated_frame, label, (sx1, y_text), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
            else:
                annotated_frame = cv2.resize(frame, (out_width, out_height), interpolation=cv2.INTER_AREA)
            
            writer.write(annotated_frame)

def main():
    args = parse_args()
    if not os.path.exists(args.model):
        print(f'No existe el modelo: {args.model}')
        return 1

    model, reid_model, device = initialize_models(args)
    video_paths = load_video_paths(args.video_dir)
    video_ios = setup_video_ios(args, video_paths)
    num_cams = len(video_paths)

    person_dbs = [PersonDatabase() for _ in range(num_cams)]
    counters = {
        'reid_detections': 0,
        'skeleton_detections': 0,
        'iou_assignments': 0,
        'sim_assignments': 0,
        'reappear_assignments': 0
    }

    # Processar frames para assign IDs locais e coletar embeddings
    print("Procesando videos para IDs locales...")
    frame_index = 0
    all_embeddings = [[] for _ in range(num_cams)]
    caps = [io[0] for io in video_ios]
    writers = [io[1] for io in video_ios]
    while True:
        frames = []
        for cap in caps:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        if len(frames) != num_cams:
            break
        frame_index += 1
        if args.skip > 0 and (frame_index % (args.skip + 1)) != 1:
            continue

        for cam_idx in range(num_cams):
            frame = frames[cam_idx]
            annotated_frame, detections = process_frame_for_camera(frame, model, reid_model, args, person_dbs[cam_idx], frame_index, counters, *video_ios[cam_idx][2:4], cam_idx)
            for local_id, feat in detections:
                if feat is not None:
                    all_embeddings[cam_idx].append((local_id, feat))
            writers[cam_idx].write(annotated_frame)
            if not args.no_display:
                cv2.imshow(f'Cam {cam_idx} - Re-ID', annotated_frame)

        if not args.no_display:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            writers[cam_idx].write(annotated_frame)
            if not args.no_display:
                cv2.imshow(f'Cam {cam_idx} - Re-ID', annotated_frame)

        if not args.no_display:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    # Coletar embeddings globais
    global_embeddings = []
    for cam_idx, emb_list in enumerate(all_embeddings):
        for local_id, feat in emb_list:
            global_embeddings.append((cam_idx, local_id, feat))

    # Calcular matriz de similitud global
    sim_matrix = compute_global_similarity_matrix(global_embeddings)

    # Clustering para IDs globais
    global_id_map = cluster_global_ids(global_embeddings, sim_matrix, args.cluster_eps, args.cluster_min_samples)

    # Mostrar diccionario global
    print("\nDiccionario Global ID:")
    for (cam, local_id), global_id in global_id_map.items():
        print(f"Global ID {global_id} <- Cam {cam}, Local ID {local_id}")

    # Atualizar videos com IDs globais (re-processar)
    for cap, _, _, _, _, _ in video_ios:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset para re-processar
    update_frames_with_global_ids(video_ios, person_dbs, global_id_map, args, model, reid_model)

    # Estatísticas finais
    print('\n=== ESTADISTICAS FINALES ===')
    for cam_idx in range(num_cams):
        print(f'Cam {cam_idx}: Personas unicas {len(person_dbs[cam_idx])}')
    print(f'ReID embeddings: {counters["reid_detections"]} | Esqueleto: {counters["skeleton_detections"]}')
    print(f'Asignaciones IoU: {counters["iou_assignments"]} | Sim: {counters["sim_assignments"]} | Reapariciones: {counters["reappear_assignments"]}')

    # Liberar recursos
    for cap, writer, _, _, _, output_path in video_ios:
        cap.release()
        writer.release()
        print(f'Video guardado: {output_path}')
    cv2.destroyAllWindows()

    return 0

if __name__ == '__main__':
    sys.exit(main())