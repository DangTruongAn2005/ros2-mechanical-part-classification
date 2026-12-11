"""Bộ nhận diện sản phẩm: ưu tiên ONNX Runtime (CPU), vẫn chạy được best.pt như cũ.

- Đường dẫn kết thúc bằng .onnx  -> ONNX Runtime, không cần torch/ultralytics.
- Đường dẫn khác (best.pt)       -> Ultralytics/PyTorch như bản gốc.
"""
import ast

import cv2
import numpy as np

from products import MODEL_LABELS

DEFAULT_NAMES = {0: 'gear', 1: 'nutcropper', 2: 'nutsteel'}   # theo models/README.md
NMS_IOU = 0.45


class ProductDetector:
    def __init__(self, path, confidence=0.45, threads=4):
        self.confidence = confidence
        self.path = str(path)
        self.use_onnx = self.path.lower().endswith('.onnx')
        cv2.setNumThreads(1)
        if self.use_onnx:
            self._init_onnx(int(threads))
        else:
            self._init_torch()

    # ------------------------------------------------------------------ ONNX
    def _init_onnx(self, threads):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, threads)
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(self.path, options, providers=['CPUExecutionProvider'])
        info = self.session.get_inputs()[0]
        self.input_name = info.name
        shape = info.shape                                   # [1, 3, H, W], H/W có thể là chuỗi nếu model động
        self.size_h = shape[2] if isinstance(shape[2], int) else 640
        self.size_w = shape[3] if isinstance(shape[3], int) else 640
        self.fp16 = 'float16' in info.type
        self.names = self._read_names()
        if set(self.names.values()) != set(MODEL_LABELS):
            raise ValueError(f'Unexpected trained classes: {self.names}')
        # chạy thử 2 lần để nạp bộ nhớ, tránh lần đầu bị chậm
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(2):
            self._predict_onnx(blank)

    def _read_names(self):
        raw = self.session.get_modelmeta().custom_metadata_map.get('names')
        if raw:
            try:
                names = ast.literal_eval(raw)
                return {int(key): str(value) for key, value in names.items()}
            except (ValueError, SyntaxError, AttributeError):
                pass
        return dict(DEFAULT_NAMES)

    def _predict_onnx(self, frame):
        height, width = frame.shape[:2]
        scale = min(self.size_h / height, self.size_w / width)
        new_w, new_h = int(round(width * scale)), int(round(height * scale))
        image = frame if (new_w, new_h) == (width, height) else cv2.resize(
            frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_w, pad_h = (self.size_w - new_w) / 2, (self.size_h - new_h) / 2
        top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
        left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        blob = cv2.dnn.blobFromImage(image, 1 / 255.0, (self.size_w, self.size_h), swapRB=True, crop=False)
        if self.fp16:
            blob = blob.astype(np.float16)
        output = self.session.run(None, {self.input_name: blob})[0]
        boxes, scores, class_ids = self._decode(np.asarray(output, dtype=np.float32))
        results = []
        for box, score, class_id in zip(boxes, scores, class_ids):
            first_x = float(np.clip((box[0] - left) / scale, 0, width))
            first_y = float(np.clip((box[1] - top) / scale, 0, height))
            second_x = float(np.clip((box[2] - left) / scale, 0, width))
            second_y = float(np.clip((box[3] - top) / scale, 0, height))
            class_id = int(class_id)
            if class_id not in self.names:
                continue
            model_label = self.names[class_id]
            results.append({'class': MODEL_LABELS[model_label], 'model_label': model_label,
                            'class_id': class_id, 'confidence': float(score),
                            'bbox': [first_x, first_y, second_x, second_y],
                            'pixel': [(first_x + second_x) / 2, (first_y + second_y) / 2]})
        results.sort(key=lambda item: item['confidence'], reverse=True)
        return results

    def _decode(self, output):
        """Trả về (xyxy trong ảnh đã letterbox, điểm, id lớp). Hỗ trợ 2 kiểu xuất của Ultralytics."""
        output = output[0] if output.ndim == 3 else output
        classes = len(self.names)
        if output.shape[1] == 6:                              # end-to-end (YOLO26): [x1,y1,x2,y2,điểm,lớp]
            keep = output[:, 4] >= self.confidence
            output = output[keep]
            return output[:, :4], output[:, 4], output[:, 5].astype(int)
        if output.shape[0] == 4 + classes:                    # kiểu cũ (4+nc, số anchor) -> cần NMS
            output = output.T
        scores_all = output[:, 4:4 + classes]
        scores = scores_all.max(axis=1)
        keep = scores >= self.confidence
        output, scores, scores_all = output[keep], scores[keep], scores_all[keep]
        if len(scores) == 0:
            return np.zeros((0, 4)), scores, np.zeros(0, dtype=int)
        class_ids = scores_all.argmax(axis=1)
        center_x, center_y, box_w, box_h = output[:, 0], output[:, 1], output[:, 2], output[:, 3]
        corners = np.stack([center_x - box_w / 2, center_y - box_h / 2,
                            center_x + box_w / 2, center_y + box_h / 2], axis=1)
        rects = np.stack([corners[:, 0], corners[:, 1], box_w, box_h], axis=1).tolist()
        picked = np.array(cv2.dnn.NMSBoxes(rects, scores.tolist(), self.confidence, NMS_IOU)).reshape(-1)
        return corners[picked], scores[picked], class_ids[picked]

    # ----------------------------------------------------------------- PyTorch
    def _init_torch(self):
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(2)
        self.model = YOLO(self.path, task='detect')
        self.names = self.model.names
        if set(self.names.values()) != set(MODEL_LABELS):
            raise ValueError(f'Unexpected trained classes: {self.names}')
        self.model.predict(np.zeros((480, 640, 3), dtype=np.uint8), conf=self.confidence, imgsz=640,
                           device='cpu', verbose=False)

    def _predict_torch(self, frame):
        import torch
        if torch.get_num_threads() != 2:
            torch.set_num_threads(2)
        prediction = self.model.predict(frame, conf=self.confidence, imgsz=640, device='cpu', verbose=False)[0]
        results = []
        for box in prediction.boxes:
            class_id = int(box.cls.item())
            model_label = self.names[class_id]
            first_x, first_y, second_x, second_y = map(float, box.xyxy[0].tolist())
            results.append({'class': MODEL_LABELS[model_label], 'model_label': model_label,
                            'class_id': class_id, 'confidence': float(box.conf.item()),
                            'bbox': [first_x, first_y, second_x, second_y],
                            'pixel': [(first_x + second_x) / 2, (first_y + second_y) / 2]})
        return results

    def predict(self, frame):
        return self._predict_onnx(frame) if self.use_onnx else self._predict_torch(frame)
