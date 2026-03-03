import os
import sys
import time
import argparse
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from sklearn.metrics.pairwise import cosine_similarity
from collections import deque
from typing import Optional

# Permitir carga simultanea de librerias MKL / OpenMP
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

DEFAULT_VIDEO_PATH = r"C:\Users\Carlo\Desktop\CRIARTE\data\Video Project2.mp4"

def parse_args():
    parser = argparse.ArgumentParser(description='Pose Re-ID skeleton basado en video')
    parser.add_argument('video', nargs='?', default=DEFAULT_VIDEO_PATH, help='Ruta al archivo de video a procesar (si se omite usa el video por defecto)')
    parser.add_argument('--model', type=str, default='yolov8n-pose.pt', help='Modelo YOLOv8 pose (.pt)')
    parser.add_argument('--device', type=str, default=None, help='Dispositivo torch: cuda, cuda:0, cpu')
    parser.add_argument('--sim-threshold', type=float, default=0.75, help='Umbral de similitud (0-1)')
    parser.add_argument('--iou-threshold', type=float, default=0.35, help='Umbral IoU para emparejar con historial reciente')
    parser.add_argument('--max-age', type=int, default=30, help='Cuadros max sin ver una persona para usar IoU (memoria corta)')
    parser.add_argument('--feature-history', type=int, default=10, help='Longitud del historial para promediar el descriptor por persona')
    parser.add_argument('--conf', type=float, default=0.25, help='Confianza minima deteccion YOLO')
    parser.add_argument('--resize-width', type=int, default=0, help='Redimensionar ancho (0 = mantener; si ambos 0 se aplica --scale)')
    parser.add_argument('--resize-height', type=int, default=0, help='Redimensionar alto (0 = mantener; si ambos 0 se aplica --scale)')
    parser.add_argument('--skip', type=int, default=0, help='Saltar N frames entre inferencias (0 = ninguno)')
    parser.add_argument('--force-default', action='store_true', help='Ignora argumento video y usa siempre el video por defecto')
    parser.add_argument('--output', type=str, default='', help='Ruta de salida del video procesado (por defecto mismo nombre con _reid.mp4)')
    parser.add_argument('--codec', type=str, default='mp4v', help='FourCC para VideoWriter (ej: mp4v, XVID, avc1)')
    parser.add_argument('--no-display', action='store_true', help='No mostrar ventana, solo guardar el video')
    parser.add_argument('--scale', type=float, default=0.5, help='Factor de escala para reducir tamaño (por defecto 0.5 = mitad). Ignorado si se usa resize-width/height.')
    # Opciones ReID por imagen (OSNet via torchreid)
    parser.add_argument('--use-reid', action='store_true', help='Usar un modelo ReID (OSNet) para embeddings por persona (mejor precisión).')
    parser.add_argument('--reid-model', type=str, default='osnet_x0_25', help='Nombre del modelo ReID en torchreid (ej: osnet_x0_25, osnet_x0_5, osnet_x1_0).')
    parser.add_argument('--reid-size', type=int, default=256, help='Tamaño de resize cuadrado para el crop de persona (ej: 256).')
    parser.add_argument('--reid-threshold', type=float, default=0.6, help='Umbral de similitud coseno para embeddings ReID (0-1).')
    parser.add_argument('--reappear-threshold', type=float, default=0.8, help='Umbral de similitud para reapariciones de IDs viejos (0-1).')
    return parser.parse_args()


def extract_skeleton_features(keypoints: np.ndarray):
    # Mejor descriptor: normaliza por cadera, incluye longitudes y ángulos articulares.
    # keypoints: (17, 3) -> x, y, conf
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


def find_or_create_person_id(skeleton_features: np.ndarray, db: dict, next_id_ref: dict, similarity_threshold: float):
    # Ya no se usa en el flujo principal; se mantiene por compatibilidad si alguien lo llama.
    if skeleton_features is None:
        return None
    if not db:
        pid = next_id_ref['value']
        next_id_ref['value'] += 1
        db[pid] = {
            'feat': skeleton_features.copy(),
            'hist': deque([skeleton_features.copy()], maxlen=10),
            'bbox': None,
            'last_seen': 0,
            'misses': 0
        }
        return pid


def iou_xyxy(a, b):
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


def assign_ids_greedy(det_features: list, det_boxes: list, db: dict, next_id_ref: dict,
                      similarity_threshold: float, iou_threshold: float, frame_index: int,
                      max_age: int, feature_history: int, reappear_threshold: float = 0.8, counters: dict = None):
    if counters is None:
        counters = {}
    counters.setdefault('iou_assignments', 0)
    counters.setdefault('sim_assignments', 0)
    counters.setdefault('reappear_assignments', 0)
    assigned = [None] * len(det_features)
    existing_ids = list(db.keys())

    # 1) Intento por IoU con historiales recientes
    recent_ids = [pid for pid in existing_ids if (frame_index - db[pid]['last_seen']) <= max_age and db[pid]['bbox'] is not None]
    iou_pairs = []  # (sim, det_i, pid)
    for i, box in enumerate(det_boxes):
        if box is None:
            continue
        for pid in recent_ids:
            iou = iou_xyxy(box, db[pid]['bbox'])
            if iou >= iou_threshold:
                iou_pairs.append((iou, i, pid))
    iou_pairs.sort(key=lambda x: x[0], reverse=True)
    used_dets = set()
    used_ids = set()
    for iou, det_i, pid in iou_pairs:
        if det_i in used_dets or pid in used_ids:
            continue
        assigned[det_i] = pid
        used_dets.add(det_i)
        used_ids.add(pid)
        counters['iou_assignments'] += 1

    # 2) Emparejamiento por descriptor (coseno) para los que quedaron
    sim_pairs = []  # (sim, det_i, pid)
    for i, feat in enumerate(det_features):
        if i in used_dets or feat is None:
            continue
        for pid in existing_ids:
            if pid in used_ids:
                continue
            ref = db[pid]['feat'] if isinstance(db[pid], dict) else db[pid]
            sim = float(cosine_similarity(feat.reshape(1, -1), ref.reshape(1, -1))[0][0])
            if sim >= similarity_threshold:
                sim_pairs.append((sim, i, pid))
    sim_pairs.sort(key=lambda x: x[0], reverse=True)
    for sim, det_i, pid in sim_pairs:
        if det_i in used_dets or pid in used_ids:
            continue
        assigned[det_i] = pid
        used_dets.add(det_i)
        used_ids.add(pid)
        counters['sim_assignments'] += 1

    # 2.5) Etapa de reaparición: emparejar con IDs viejos usando similitud alta
    reappear_pairs = []
    for i, feat in enumerate(det_features):
        if assigned[i] is not None or feat is None:
            continue
        for pid in existing_ids:
            if pid in used_ids:
                continue
            ref = db[pid]['feat']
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
        if pid not in db or not isinstance(db[pid], dict):
            db[pid] = {'feat': feat.copy() if feat is not None else None,
                       'hist': deque(maxlen=feature_history),
                       'bbox': box,
                       'last_seen': frame_index,
                       'misses': 0}
            if feat is not None:
                db[pid]['hist'].append(feat.copy())
        else:
            if feat is not None:
                db[pid]['hist'].append(feat.copy())
                avg = np.mean(np.stack(db[pid]['hist'], axis=0), axis=0)
                n = np.linalg.norm(avg)
                db[pid]['feat'] = (avg / n) if n > 1e-6 else avg
            db[pid]['bbox'] = box
            db[pid]['last_seen'] = frame_index
            db[pid]['misses'] = 0

    # 4) Crea nuevos IDs para detecciones no emparejadas con descriptor válido
    for i, feat in enumerate(det_features):
        if assigned[i] is None and feat is not None:
            pid = next_id_ref['value']
            next_id_ref['value'] += 1
            box = det_boxes[i]
            hist = deque([feat.copy()], maxlen=feature_history)
            db[pid] = {
                'feat': feat.copy(),
                'hist': hist,
                'bbox': box,
                'last_seen': frame_index,
                'misses': 0
            }
            assigned[i] = pid

    # 5) Incrementa misses para no emparejados (opcional limpieza futura)
    for pid in existing_ids:
        if pid not in used_ids and (frame_index - db[pid]['last_seen']) >= 0:
            db[pid]['misses'] = db[pid].get('misses', 0) + 1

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


def main():
    args = parse_args()
    video_path = DEFAULT_VIDEO_PATH if args.force_default else args.video
    if not os.path.exists(video_path):
        print(f'No existe el video: {video_path}')
        return 1
    if not os.path.exists(args.model):
        print(f'No existe el modelo: {args.model}')
        return 1

    device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Usando dispositivo: {device}')
    model = YOLO(args.model).to(device)
    # ReID opcional
    reid_model = None
    if args.use_reid:
        try:
            reid_model = setup_reid_model(args.reid_model, device)
        except Exception as e:
            reid_model = None
            print(f'Error cargando ReID: {e}')
        if reid_model is None:
            print('Aviso: torchreid no está disponible. Usaré descriptor por esqueleto (fallback).')
            args.use_reid = False
        else:
            print(f'ReID activado: {args.reid_model}')

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('No se pudo abrir el video')
        return 1

    if args.resize_width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.resize_width)
    if args.resize_height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.resize_height)

    person_database = {}
    next_person_id_ref = {'value': 1}
    similarity_threshold = args.sim_threshold

    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if fps_in is None or fps_in <= 0:
        fps_in = 30.0
    out_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    out_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if args.resize_width > 0:
        out_width = args.resize_width
    if args.resize_height > 0:
        out_height = args.resize_height
    elif args.scale != 1.0 and args.scale > 0:
        out_width = max(1, int(out_width * args.scale))
        out_height = max(1, int(out_height * args.scale))
    # Construir directorio de salida 'data_procesed' junto al video fuente
    processed_dir = os.path.join(os.path.dirname(video_path), 'data_procesed')
    os.makedirs(processed_dir, exist_ok=True)
    if args.output:
        # Si el usuario solo da un nombre, lo ponemos dentro de data_procesed
        if os.path.dirname(args.output.strip()) == '':
            output_path = os.path.join(processed_dir, args.output.strip())
        else:
            output_path = args.output
    else:
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        output_path = os.path.join(processed_dir, f"{base_name}_reid.mp4")
    fourcc = cv2.VideoWriter_fourcc(*args.codec)
    writer = cv2.VideoWriter(output_path, fourcc, fps_in, (out_width, out_height))
    if not writer.isOpened():
        print(f'No se pudo abrir writer para {output_path}')
        return 1

    fps_counter = 0
    start_time = time.time()
    fps = 0.0
    frame_index = 0

    # Contadores para diagnostico
    counters = {
        'reid_detections': 0,
        'skeleton_detections': 0,
        'iou_assignments': 0,
        'sim_assignments': 0,
        'reappear_assignments': 0
    }

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print('Fin del video o error de lectura')
                break
            frame_index += 1
            if args.skip > 0 and (frame_index % (args.skip + 1)) != 1:
                continue

            results = model.predict(frame, device=device, verbose=False, conf=args.conf)
            if not results:
                continue
            annotated_frame = results[0].plot()
            orig_h, orig_w = annotated_frame.shape[:2]
            scale_x = out_width / float(orig_w) if orig_w > 0 else 1.0
            scale_y = out_height / float(orig_h) if orig_h > 0 else 1.0
            if (annotated_frame.shape[1] != out_width) or (annotated_frame.shape[0] != out_height):
                annotated_frame = cv2.resize(annotated_frame, (out_width, out_height), interpolation=cv2.INTER_AREA)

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
                        features = compute_reid_embedding(crop, reid_model, device, args.reid_size)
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
                    db=person_database,
                    next_id_ref=next_person_id_ref,
                    similarity_threshold=(args.reid_threshold if args.use_reid else similarity_threshold),
                    iou_threshold=args.iou_threshold,
                    frame_index=frame_index,
                    max_age=args.max_age,
                    feature_history=args.feature_history,
                    reappear_threshold=args.reappear_threshold,
                    counters=counters,
                )

                for i in range(n):
                    pid = assigned_ids[i]
                    if pid is None:
                        continue
                    x1, y1 = det_xy[i]
                    label = f'ID: {pid}'
                    sx1 = int(x1 * scale_x)
                    sy1 = int(y1 * scale_y)
                    y_text = max(0, sy1 - int(15 * scale_y))
                    cv2.putText(annotated_frame, label, (sx1, y_text), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
                    cv2.putText(annotated_frame, label, (sx1, y_text), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

            fps_counter += 1
            elapsed_time = time.time() - start_time
            if elapsed_time > 1.0:
                fps = fps_counter / elapsed_time
                fps_counter = 0
                start_time = time.time()

            cv2.putText(annotated_frame, f'FPS: {fps:.2f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f'Personas unicas: {len(person_database)}', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(annotated_frame, f'Umbral similitud: {similarity_threshold:.2f}', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(annotated_frame, f'Frame: {frame_index}', (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

            writer.write(annotated_frame)
            if not args.no_display:
                cv2.imshow('Skeleton-based Re-ID (Video)', annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('+'):
                    similarity_threshold = min(0.99, similarity_threshold + 0.02)
                    print(f'Umbral: {similarity_threshold:.2f}')
                elif key == ord('-'):
                    similarity_threshold = max(0.70, similarity_threshold - 0.02)
                    print(f'Umbral: {similarity_threshold:.2f}')
                elif key == ord('r'):
                    person_database.clear()
                    next_person_id_ref['value'] = 1
                    print('Base de datos reseteada')

        print('\n=== ESTADISTICAS FINALES ===')
        print(f'FPS promedio: {fps:.2f}')
        print(f'Personas unicas detectadas: {len(person_database)}')
        print(f'IDs asignados: {list(person_database.keys())}')
        print(f'ReID embeddings usados: {counters["reid_detections"]} | Fallback esqueleto: {counters["skeleton_detections"]} | Asignaciones por IoU: {counters["iou_assignments"]} | ReID assignments: {counters["sim_assignments"] + counters["reappear_assignments"]}')
        print(f'Video guardado en: {output_path}')
    except KeyboardInterrupt:
        print('\nInterrupcion manual')
    except Exception as e:
        print(f'Error: {e}')
        import traceback; traceback.print_exc()
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    return 0

if __name__ == '__main__':
    sys.exit(main())
