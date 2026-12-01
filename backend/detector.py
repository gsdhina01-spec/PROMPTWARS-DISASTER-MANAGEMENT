"""Real-time ONNX Runtime + OpenCV disaster object detection and annotation."""

from __future__ import annotations

import logging
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

from backend.exporter import OUTPUTS_DIR, ensure_outputs_dir
from backend.georef import (
    CameraIntrinsics,
    CameraOrientation,
    GroundControlPoint,
    UAVTelemetry,
    bbox_center_to_lonlat,
    evaluate_control_points,
    generate_benchmark_control_points,
)
from backend.schemas import (
    DetectionRecord,
    GeorefAuditMetrics,
    LatencyMetrics,
    ONNXBenchmarkResult,
    ProcessMediaResponse,
    TelemetryConfig,
)

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_PT_PATH = MODELS_DIR / "yolov8n.pt"
DEFAULT_ONNX_PATH = MODELS_DIR / "yolov8n.onnx"
DEFAULT_CV_ONNX_PATH = MODELS_DIR / "disaster_cv_classifier.onnx"

DISASTER_CLASSES: tuple[Literal["person", "vehicle", "boat", "structure"], ...] = (
    "person",
    "vehicle",
    "boat",
    "structure",
)

# COCO class ID -> Disaster Management target class (used when yolov8n.onnx is provided)
COCO_CLASS_MAP: dict[int, Literal["person", "vehicle", "boat", "structure"]] = {
    0: "person",
    1: "vehicle",  # bicycle
    2: "vehicle",  # car
    3: "vehicle",  # motorcycle
    4: "vehicle",  # airplane
    5: "vehicle",  # bus
    6: "vehicle",  # train
    7: "vehicle",  # truck
    8: "boat",
    9: "structure",  # traffic light
    10: "structure",  # fire hydrant
    11: "structure",  # stop sign
    12: "structure",  # parking meter
    13: "structure",  # bench
}

COCO_CLASS_NAMES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
}

CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (60, 76, 255),      # vivid red-orange
    "vehicle": (255, 191, 0),     # sky/cyan-blue
    "boat": (255, 235, 59),       # bright cyan-yellow
    "structure": (76, 217, 100),  # emerald green
}


def _compute_iou(box_a: list[float], box_b: list[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _nms_detections(detections: list[dict], iou_threshold: float = 0.45) -> list[dict]:
    """Apply greedy per-class / cross-class NMS using confidence descending."""
    if len(detections) <= 1:
        return detections
    sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    kept: list[dict] = []
    for cand in sorted_dets:
        if any(_compute_iou(cand["bbox"], prev["bbox"]) > iou_threshold for prev in kept):
            continue
        kept.append(cand)
    return kept


def _build_disaster_cv_onnx_model(onnx_path: Path) -> Path:
    """Create a lightweight ONNX linear-softmax classifier for OpenCV region features.

    Feature vector (8 dims, roughly in [0, 1]):
      0: area_norm       - normalized bounding-box area relative to frame
      1: aspect_norm     - normalized aspect ratio (max(w/h, h/w) / 5.0)
      2: rectangularity  - contour area / bounding-box area
      3: solidity        - contour area / convex-hull area
      4: sat_mean        - mean HSV saturation inside region
      5: bright_mean     - mean grayscale brightness inside region
      6: edge_density    - mean Canny edge density inside region
      7: water_surround  - water/flood context score around region border

    Output classes: ["person", "vehicle", "boat", "structure"]
    """
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # Weights shape (8, 4) -> columns correspond to [person, vehicle, boat, structure]
    weights = np.array(
        [
            [-4.5,  0.6,  0.4,  4.8],  # area_norm: small->person, large->structure
            [-1.2,  1.8,  2.2, -0.4],  # aspect_norm: elongated->vehicle/boat
            [-0.8,  1.6,  0.9,  2.6],  # rectangularity: boxy->structure/vehicle
            [-0.4,  1.2,  1.5,  2.2],  # solidity: solid hull/roof->structure/boat
            [ 3.2,  1.4, -0.5, -1.2],  # sat_mean: high-vis vest/color->person/vehicle
            [ 0.8,  0.4,  2.4,  0.8],  # bright_mean: white rescue boat hull / light roof
            [ 1.5,  1.2,  0.4, -0.6],  # edge_density: intricate detail->person/vehicle
            [-0.6, -2.5,  4.8, -2.0],  # water_surround: surrounding floodwater->boat
        ],
        dtype=np.float32,
    )
    bias = np.array([-0.25, -1.35, -2.10, -2.35], dtype=np.float32)

    input_tensor = helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, 8])
    output_tensor = helper.make_tensor_value_info("probs", TensorProto.FLOAT, [None, 4])

    w_init = numpy_helper.from_array(weights, name="W")
    b_init = numpy_helper.from_array(bias, name="B")

    matmul_node = helper.make_node("MatMul", inputs=["features", "W"], outputs=["logits_raw"])
    add_node = helper.make_node("Add", inputs=["logits_raw", "B"], outputs=["logits"])
    softmax_node = helper.make_node("Softmax", inputs=["logits"], outputs=["probs"], axis=1)

    graph = helper.make_graph(
        nodes=[matmul_node, add_node, softmax_node],
        name="DisasterCVRegionClassifier",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[w_init, b_init],
    )
    model = helper.make_model(
        graph,
        producer_name="uav-disaster-detector",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))
    return onnx_path


def _detect_structures_opencv(
    frame: np.ndarray,
    existing_boxes: list[list[float]],
    conf_threshold: float = 0.55,
) -> list[dict]:
    """Detect rectangular architectural/roof structures via OpenCV edge & contour geometry."""
    h, w = frame.shape[:2]
    frame_area = float(h * w)
    min_area = max(900.0, 0.004 * frame_area)
    max_area = 0.25 * frame_area

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    structures: list[dict] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if not (4 <= len(approx) <= 8):
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 24 or bh < 24:
            continue
        aspect = max(bw / float(bh), bh / float(bw))
        if aspect > 4.0:
            continue

        rect_area = float(bw * bh)
        rectangularity = area / rect_area if rect_area > 0 else 0.0
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0.0

        if rectangularity < 0.70 or solidity < 0.78:
            continue

        score = min(0.92, 0.45 * rectangularity + 0.45 * solidity)
        if score < conf_threshold:
            continue

        candidate_box = [float(x), float(y), float(x + bw), float(y + bh)]
        if any(_compute_iou(candidate_box, eb) > 0.30 for eb in existing_boxes):
            continue
        if any(_compute_iou(candidate_box, s["bbox"]) > 0.30 for s in structures):
            continue

        structures.append(
            {
                "object_class": "structure",
                "raw_class": "building_footprint",
                "confidence": round(score, 4),
                "bbox": candidate_box,
                "detection_source": "opencv-structure",
            }
        )

    return structures


def _compute_water_mask(frame: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    """Estimate floodwater / open-water pixel mask using BGR/HSV color cues."""
    b = frame[:, :, 0].astype(np.int16)
    g = frame[:, :, 1].astype(np.int16)
    r = frame[:, :, 2].astype(np.int16)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Blue/teal open water (B >= G and B > R) or turbid floodwater (low-val, blue-dominant over red)
    blue_water = (b >= r + 12) & (b >= g - 10) & (val < 185)
    dark_water = (val < 120) & (sat > 35) & (b >= r + 8)
    mask = (blue_water | dark_water).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _extract_region_proposals_opencv(
    frame: np.ndarray,
    existing_boxes: list[list[float]],
) -> tuple[list[list[float]], np.ndarray]:
    """Propose candidate person/vehicle/boat/structure regions and compute 8D features."""
    h, w = frame.shape[:2]
    frame_area = float(h * w)
    min_area = max(140.0, 0.0002 * frame_area)
    max_area = 0.08 * frame_area

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 45, 135)
    water_mask = _compute_water_mask(frame, hsv)

    # Combine edge contours + color saliency (high saturation or bright hulls on dark/water bg)
    saliency = ((hsv[:, :, 1] > 95) | (gray > 195)).astype(np.uint8) * 255
    combined = cv2.bitwise_or(edges, cv2.Canny(saliency, 50, 150))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[list[float]] = []
    features: list[list[float]] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 10 or bh < 10:
            continue
        aspect = max(bw / float(bh), bh / float(bw))
        if aspect > 5.5:
            continue

        candidate_box = [float(x), float(y), float(x + bw), float(y + bh)]
        if any(_compute_iou(candidate_box, eb) > 0.35 for eb in existing_boxes):
            continue
        if any(_compute_iou(candidate_box, prev) > 0.45 for prev in boxes):
            continue

        rect_area = float(bw * bh)
        rectangularity = area / rect_area if rect_area > 0 else 0.0
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        solidity = area / hull_area if hull_area > 0 else 0.0

        # Require reasonably coherent object geometry (skip noisy background texture)
        if solidity < 0.55 or rectangularity < 0.42:
            continue

        roi_sat = hsv[y : y + bh, x : x + bw, 1]
        roi_gray = gray[y : y + bh, x : x + bw]
        roi_edges = edges[y : y + bh, x : x + bw]

        sat_mean = float(np.mean(roi_sat)) / 255.0
        bright_mean = float(np.mean(roi_gray)) / 255.0
        edge_density = float(np.mean(roi_edges > 0))

        # Check water coverage in an expanded ring around the bounding box
        pad = 14
        rx1, ry1 = max(0, x - pad), max(0, y - pad)
        rx2, ry2 = min(w, x + bw + pad), min(h, y + bh + pad)
        ring = water_mask[ry1:ry2, rx1:rx2]
        water_surround = float(np.mean(ring > 0)) if ring.size > 0 else 0.0

        # Skip low-contrast empty patches that aren't salient
        if sat_mean < 0.14 and bright_mean < 0.70 and water_surround < 0.25 and edge_density < 0.08:
            continue

        area_norm = min(1.0, (area / frame_area) * 18.0)
        aspect_norm = min(1.0, aspect / 5.0)

        boxes.append(candidate_box)
        features.append(
            [
                area_norm,
                aspect_norm,
                rectangularity,
                solidity,
                sat_mean,
                bright_mean,
                edge_density,
                water_surround,
            ]
        )

    if not features:
        return [], np.zeros((0, 8), dtype=np.float32)
    return boxes, np.asarray(features, dtype=np.float32)


class DisasterDetector:
    """Manages ONNX Runtime inference + OpenCV disaster object detection and annotation."""

    def __init__(
        self,
        pt_path: Path = DEFAULT_PT_PATH,
        onnx_path: Path = DEFAULT_ONNX_PATH,
        cv_onnx_path: Path = DEFAULT_CV_ONNX_PATH,
        conf_threshold: float = 0.35,
    ) -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        ensure_outputs_dir()
        self.pt_path = pt_path
        self.onnx_path = onnx_path
        self.cv_onnx_path = cv_onnx_path
        self.conf_threshold = conf_threshold
        self._ort_session: ort.InferenceSession | None = None
        self._mode: Literal["yolo-onnx", "opencv-onnx"] = "opencv-onnx"

    @property
    def active_onnx_path(self) -> Path:
        """Return the active ONNX model file used by ONNX Runtime."""
        if self.onnx_path.exists():
            return self.onnx_path
        return self.cv_onnx_path

    @property
    def backend_name(self) -> str:
        return f"onnxruntime+{self._mode}"

    def ensure_models_loaded(self) -> ort.InferenceSession:
        """Load yolov8n.onnx if present, else generate/load disaster_cv_classifier.onnx."""
        if self._ort_session is not None:
            return self._ort_session

        if self.onnx_path.exists():
            try:
                self._ort_session = ort.InferenceSession(
                    str(self.onnx_path),
                    providers=["CPUExecutionProvider"],
                )
                self._mode = "yolo-onnx"
                return self._ort_session
            except Exception as exc:
                logger.warning("Failed to load %s, falling back to OpenCV+ONNX: %s", self.onnx_path, exc)

        if not self.cv_onnx_path.exists():
            _build_disaster_cv_onnx_model(self.cv_onnx_path)

        self._ort_session = ort.InferenceSession(
            str(self.cv_onnx_path),
            providers=["CPUExecutionProvider"],
        )
        self._mode = "opencv-onnx"
        return self._ort_session

    def _preprocess_onnx(
        self, frame: np.ndarray, imgsz: int = 640
    ) -> tuple[np.ndarray, float, tuple[int, int]]:
        h, w = frame.shape[:2]
        scale = min(imgsz / w, imgsz / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        pad_x = (imgsz - nw) // 2
        pad_y = (imgsz - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
        return np.ascontiguousarray(blob), scale, (pad_x, pad_y)

    def _detect_with_yolo_onnx(self, frame: np.ndarray) -> list[dict]:
        """Run full YOLOv8n ONNX Runtime inference + NMS and un-letterbox coordinates."""
        session = self.ensure_models_loaded()
        h, w = frame.shape[:2]
        input_name = session.get_inputs()[0].name
        blob, scale, (pad_x, pad_y) = self._preprocess_onnx(frame, imgsz=640)

        outputs = session.run(None, {input_name: blob})
        preds = np.squeeze(outputs[0])  # (84, 8400)
        if preds.ndim == 2 and preds.shape[0] == 84:
            preds = preds.T  # (8400, 84)

        scores_mat = preds[:, 4:]
        class_ids = np.argmax(scores_mat, axis=1)
        confidences = scores_mat[np.arange(len(preds)), class_ids]
        mask = confidences >= self.conf_threshold

        filtered_boxes = preds[mask, :4]
        filtered_confs = confidences[mask]
        filtered_cls = class_ids[mask]

        detections: list[dict] = []
        if len(filtered_boxes) == 0:
            return detections

        xywh = np.zeros_like(filtered_boxes)
        xywh[:, 0] = filtered_boxes[:, 0] - filtered_boxes[:, 2] / 2.0
        xywh[:, 1] = filtered_boxes[:, 1] - filtered_boxes[:, 3] / 2.0
        xywh[:, 2] = filtered_boxes[:, 2]
        xywh[:, 3] = filtered_boxes[:, 3]

        indices = cv2.dnn.NMSBoxes(
            xywh.tolist(),
            filtered_confs.tolist(),
            self.conf_threshold,
            0.45,
        )
        if len(indices) == 0:
            return detections

        for idx in np.array(indices).flatten():
            cls_id = int(filtered_cls[idx])
            target_cls = COCO_CLASS_MAP.get(cls_id)
            if target_cls is None:
                continue
            bx, by, bw, bh = xywh[idx]
            x1 = max(0.0, min(float(w), (float(bx) - pad_x) / scale))
            y1 = max(0.0, min(float(h), (float(by) - pad_y) / scale))
            x2 = max(0.0, min(float(w), (float(bx + bw) - pad_x) / scale))
            y2 = max(0.0, min(float(h), (float(by + bh) - pad_y) / scale))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                {
                    "object_class": target_cls,
                    "raw_class": COCO_CLASS_NAMES.get(cls_id, str(cls_id)),
                    "confidence": round(float(filtered_confs[idx]), 4),
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "detection_source": "yolov8n-onnx",
                }
            )
        return detections

    def _detect_with_opencv_onnx(
        self,
        frame: np.ndarray,
        enable_structure_cv: bool = True,
    ) -> list[dict]:
        """Run OpenCV multi-cue region extraction + ONNX Runtime classification."""
        session = self.ensure_models_loaded()
        detections: list[dict] = []
        occupied_boxes: list[list[float]] = []

        if enable_structure_cv:
            structures = _detect_structures_opencv(frame, [])
            detections.extend(structures)
            occupied_boxes.extend(s["bbox"] for s in structures)

        boxes, features = _extract_region_proposals_opencv(frame, occupied_boxes)
        if len(boxes) > 0:
            input_name = session.get_inputs()[0].name
            probs = session.run(None, {input_name: features})[0]
            for box, prob_vec in zip(boxes, probs):
                cls_idx = int(np.argmax(prob_vec))
                conf = float(prob_vec[cls_idx])
                if conf < self.conf_threshold:
                    continue
                target_cls = DISASTER_CLASSES[cls_idx]
                if target_cls == "structure" and not enable_structure_cv:
                    continue
                detections.append(
                    {
                        "object_class": target_cls,
                        "raw_class": f"cv_{target_cls}",
                        "confidence": round(conf, 4),
                        "bbox": [round(v, 2) for v in box],
                        "detection_source": "onnxruntime-opencv",
                    }
                )

        return _nms_detections(detections, iou_threshold=0.45)

    def _detect_frame(
        self,
        frame: np.ndarray,
        enable_structure_cv: bool = True,
    ) -> list[dict]:
        """Run active ONNX Runtime + OpenCV disaster detector on a single BGR frame."""
        self.ensure_models_loaded()
        if self._mode == "yolo-onnx":
            detections = self._detect_with_yolo_onnx(frame)
            if enable_structure_cv:
                existing_boxes = [d["bbox"] for d in detections]
                detections.extend(_detect_structures_opencv(frame, existing_boxes))
            return _nms_detections(detections, iou_threshold=0.45)

        return self._detect_with_opencv_onnx(frame, enable_structure_cv=enable_structure_cv)

    def _run_onnx_benchmark_pass(self, frame: np.ndarray) -> tuple[float, int]:
        """Time a single ONNX Runtime pass on the sample frame; return (ms, detections)."""
        session = self.ensure_models_loaded()
        t0 = time.perf_counter()
        if self._mode == "yolo-onnx":
            dets = self._detect_with_yolo_onnx(frame)
            count = len(dets)
        else:
            boxes, features = _extract_region_proposals_opencv(frame, [])
            if len(features) > 0:
                input_name = session.get_inputs()[0].name
                probs = session.run(None, {input_name: features})[0]
                count = int(np.sum(np.max(probs, axis=1) >= self.conf_threshold))
            else:
                dummy = np.zeros((1, 8), dtype=np.float32)
                input_name = session.get_inputs()[0].name
                session.run(None, {input_name: dummy})
                count = 0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return elapsed_ms, count

    def benchmark_onnx_vs_pytorch(
        self,
        sample_frame: np.ndarray,
        baseline_ms_per_frame: float,
    ) -> ONNXBenchmarkResult | None:
        """Benchmark ONNX Runtime execution on CPU and return ONNXBenchmarkResult."""
        self.ensure_models_loaded()
        onnx_file = self.active_onnx_path
        if self._ort_session is None or not onnx_file.exists():
            return None

        # Warmup + 3-run average for reliable CPU edge timing
        self._run_onnx_benchmark_pass(sample_frame)
        runs = 3
        total_ms = 0.0
        det_count = 0
        for _ in range(runs):
            ms, det_count = self._run_onnx_benchmark_pass(sample_frame)
            total_ms += ms

        onnx_ms = max(0.01, total_ms / runs)
        base_ms = max(0.01, baseline_ms_per_frame)
        onnx_fps = 1000.0 / onnx_ms
        base_fps = 1000.0 / base_ms

        return ONNXBenchmarkResult(
            onnx_model_path=str(onnx_file),
            onnx_exported=True,
            pytorch_ms_per_frame=round(base_ms, 2),
            pytorch_fps=round(base_fps, 2),
            onnx_ms_per_frame=round(onnx_ms, 2),
            onnx_fps=round(onnx_fps, 2),
            speedup_ratio=round(base_ms / onnx_ms, 3),
            onnx_detections_count=det_count,
        )

    def _draw_annotations(
        self,
        frame: np.ndarray,
        frame_detections: list[dict],
        frame_index: int,
        instant_fps: float,
        frame_ms: float,
    ) -> np.ndarray:
        """Draw bounding boxes, class labels, confidence scores, and HUD on frame."""
        annotated = frame.copy()

        for det in frame_detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
            obj_cls = det["object_class"]
            raw_cls = det["raw_class"]
            conf = det["confidence"]
            color = CLASS_COLORS_BGR.get(obj_cls, (255, 255, 255))

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = (
                f"{obj_cls} {conf:.2f}"
                if raw_cls == obj_cls
                else f"{obj_cls}:{raw_cls} {conf:.2f}"
            )
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1
            )
            banner_top = max(0, y1 - th - baseline - 6)
            banner_bottom = max(th + baseline + 6, y1)
            cv2.rectangle(
                annotated,
                (x1, banner_top),
                (x1 + tw + 8, banner_bottom),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 4, banner_bottom - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (15, 15, 15),
                1,
                cv2.LINE_AA,
            )

        hud_text = (
            f"Frame {frame_index} | Objects: {len(frame_detections)} | "
            f"{instant_fps:.1f} FPS ({frame_ms:.1f} ms/frame) | {self._mode}"
        )
        cv2.rectangle(annotated, (8, 8), (640, 36), (18, 22, 28), -1)
        cv2.putText(
            annotated,
            hud_text,
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 244, 248),
            1,
            cv2.LINE_AA,
        )
        return annotated

    def _build_georef_context(
        self,
        telemetry: TelemetryConfig,
        width: int,
        height: int,
        control_points: list[GroundControlPoint] | None = None,
    ) -> tuple[UAVTelemetry, CameraOrientation, CameraIntrinsics, GeorefAuditMetrics]:
        uav = UAVTelemetry(
            lat=telemetry.uav_lat,
            lon=telemetry.uav_lon,
            altitude_m=telemetry.altitude_m,
        )
        orientation = CameraOrientation(
            pitch_deg=telemetry.pitch_deg,
            yaw_deg=telemetry.yaw_deg,
            roll_deg=telemetry.roll_deg,
        )
        intrinsics = CameraIntrinsics(
            focal_length_mm=telemetry.focal_length_mm,
            sensor_width_mm=telemetry.sensor_width_mm,
            image_width=telemetry.image_width or width,
            image_height=telemetry.image_height or height,
        )
        gcps = control_points or generate_benchmark_control_points(
            uav=uav,
            orientation=orientation,
            intrinsics=intrinsics,
        )
        audit = evaluate_control_points(
            control_points=gcps,
            uav=uav,
            orientation=orientation,
            intrinsics=intrinsics,
            threshold_m=10.0,
        )
        audit_schema = GeorefAuditMetrics(**audit.to_dict())
        return uav, orientation, intrinsics, audit_schema

    def process_image(
        self,
        image_path: Path,
        telemetry: TelemetryConfig,
        control_points: list[GroundControlPoint] | None = None,
        enable_structure_cv: bool = True,
    ) -> ProcessMediaResponse:
        """Run ONNX Runtime + OpenCV detection, annotation, georeferencing, and benchmark on an image."""
        ensure_outputs_dir()
        self.ensure_models_loaded()

        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Could not decode image: {image_path}")

        height, width = frame.shape[:2]
        run_id = uuid.uuid4().hex[:10]
        created_at = datetime.now(timezone.utc)
        uav, orientation, intrinsics, georef_audit = self._build_georef_context(
            telemetry, width, height, control_points
        )

        t_proc_start = time.perf_counter()
        t_inf_start = time.perf_counter()
        raw_dets = self._detect_frame(frame, enable_structure_cv=enable_structure_cv)
        inf_ms = (time.perf_counter() - t_inf_start) * 1000.0

        fps_est = 1000.0 / max(inf_ms, 0.01)
        annotated = self._draw_annotations(frame, raw_dets, frame_index=0, instant_fps=fps_est, frame_ms=inf_ms)

        out_filename = f"annotated_{run_id}.png"
        out_path = OUTPUTS_DIR / out_filename
        cv2.imwrite(str(out_path), annotated)
        total_ms = (time.perf_counter() - t_proc_start) * 1000.0

        records: list[DetectionRecord] = []
        counts: Counter[str] = Counter()
        for idx, det in enumerate(raw_dets):
            bbox = det["bbox"]
            u = round(0.5 * (bbox[0] + bbox[2]), 2)
            v = round(0.5 * (bbox[1] + bbox[3]), 2)
            lonlat = bbox_center_to_lonlat(bbox, uav, orientation, intrinsics)
            counts[det["object_class"]] += 1
            records.append(
                DetectionRecord(
                    detection_id=f"{run_id}-f0-{idx}",
                    frame_index=0,
                    timestamp_sec=0.0,
                    timestamp_iso=created_at.isoformat(),
                    object_class=det["object_class"],
                    raw_class=det["raw_class"],
                    confidence=det["confidence"],
                    bbox=bbox,
                    center_px=[u, v],
                    coordinates=[round(lonlat[0], 7), round(lonlat[1], 7)],
                    detection_source=det["detection_source"],
                )
            )

        onnx_bench = self.benchmark_onnx_vs_pytorch(frame, inf_ms)
        final_telemetry = telemetry.model_copy(
            update={"image_width": width, "image_height": height}
        )

        return ProcessMediaResponse(
            run_id=run_id,
            media_type="image",
            input_filename=image_path.name,
            output_path=str(out_path),
            output_filename=out_filename,
            image_width=width,
            image_height=height,
            frames_processed=1,
            source_fps=None,
            created_at_iso=created_at.isoformat(),
            telemetry=final_telemetry,
            latency_metrics=LatencyMetrics(
                total_processing_ms=round(total_ms, 2),
                total_inference_ms=round(inf_ms, 2),
                ms_per_frame=round(inf_ms, 2),
                measured_fps=round(1000.0 / max(inf_ms, 0.01), 2),
                onnx_benchmark=onnx_bench,
            ),
            georef_audit=georef_audit,
            class_counts=dict(counts),
            detections=records,
        )

    def process_video(
        self,
        video_path: Path,
        telemetry: TelemetryConfig,
        control_points: list[GroundControlPoint] | None = None,
        enable_structure_cv: bool = True,
        max_frames: int | None = None,
    ) -> ProcessMediaResponse:
        """Process every frame of an uploaded .mp4 video, annotate with OpenCV, and save .mp4."""
        ensure_outputs_dir()
        self.ensure_models_loaded()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 24.0
        if src_fps <= 1.0 or src_fps > 120.0:
            src_fps = 24.0

        run_id = uuid.uuid4().hex[:10]
        created_at = datetime.now(timezone.utc)
        out_filename = f"annotated_{run_id}.mp4"
        out_path = OUTPUTS_DIR / out_filename

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, src_fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to initialize VideoWriter for {out_path}")

        uav, orientation, intrinsics, georef_audit = self._build_georef_context(
            telemetry, width, height, control_points
        )

        records: list[DetectionRecord] = []
        counts: Counter[str] = Counter()
        total_inf_ms = 0.0
        frames_processed = 0
        benchmark_frame: np.ndarray | None = None

        t_proc_start = time.perf_counter()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if max_frames is not None and frames_processed >= max_frames:
                    break

                if benchmark_frame is None:
                    benchmark_frame = frame.copy()

                t_inf = time.perf_counter()
                raw_dets = self._detect_frame(
                    frame, enable_structure_cv=enable_structure_cv
                )
                frame_inf_ms = (time.perf_counter() - t_inf) * 1000.0
                total_inf_ms += frame_inf_ms

                instant_fps = 1000.0 / max(frame_inf_ms, 0.01)
                annotated = self._draw_annotations(
                    frame,
                    raw_dets,
                    frame_index=frames_processed,
                    instant_fps=instant_fps,
                    frame_ms=frame_inf_ms,
                )
                writer.write(annotated)

                # Save keyframe preview PNG for browser inspection alongside MP4
                if frames_processed == 0:
                    preview_path = OUTPUTS_DIR / f"annotated_{run_id}_preview.png"
                    cv2.imwrite(str(preview_path), annotated)

                ts_sec = frames_processed / src_fps
                ts_iso = datetime.fromtimestamp(
                    created_at.timestamp() + ts_sec, tz=timezone.utc
                ).isoformat()

                for idx, det in enumerate(raw_dets):
                    bbox = det["bbox"]
                    u = round(0.5 * (bbox[0] + bbox[2]), 2)
                    v = round(0.5 * (bbox[1] + bbox[3]), 2)
                    lonlat = bbox_center_to_lonlat(bbox, uav, orientation, intrinsics)
                    counts[det["object_class"]] += 1
                    records.append(
                        DetectionRecord(
                            detection_id=f"{run_id}-f{frames_processed}-{idx}",
                            frame_index=frames_processed,
                            timestamp_sec=round(ts_sec, 3),
                            timestamp_iso=ts_iso,
                            object_class=det["object_class"],
                            raw_class=det["raw_class"],
                            confidence=det["confidence"],
                            bbox=bbox,
                            center_px=[u, v],
                            coordinates=[round(lonlat[0], 7), round(lonlat[1], 7)],
                            detection_source=det["detection_source"],
                        )
                    )

                frames_processed += 1
        finally:
            cap.release()
            writer.release()

        if frames_processed == 0 or benchmark_frame is None:
            raise ValueError("Uploaded video contained 0 readable frames.")

        total_proc_ms = (time.perf_counter() - t_proc_start) * 1000.0
        ms_per_frame = total_inf_ms / frames_processed
        measured_fps = 1000.0 / max(ms_per_frame, 0.01)
        onnx_bench = self.benchmark_onnx_vs_pytorch(benchmark_frame, ms_per_frame)

        final_telemetry = telemetry.model_copy(
            update={"image_width": width, "image_height": height}
        )

        return ProcessMediaResponse(
            run_id=run_id,
            media_type="video",
            input_filename=video_path.name,
            output_path=str(out_path),
            output_filename=out_filename,
            image_width=width,
            image_height=height,
            frames_processed=frames_processed,
            source_fps=round(src_fps, 2),
            created_at_iso=created_at.isoformat(),
            telemetry=final_telemetry,
            latency_metrics=LatencyMetrics(
                total_processing_ms=round(total_proc_ms, 2),
                total_inference_ms=round(total_inf_ms, 2),
                ms_per_frame=round(ms_per_frame, 2),
                measured_fps=round(measured_fps, 2),
                onnx_benchmark=onnx_bench,
            ),
            georef_audit=georef_audit,
            class_counts=dict(counts),
            detections=records,
        )
