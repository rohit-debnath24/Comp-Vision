import cv2 # type: ignore
import numpy as np # type: ignore
import os

# Windows CUDA DLL Fix: ONNX Runtime often fails to find CUDA DLLs on its own.
# Since we installed torch with CUDA 12 support, we can "borrow" its DLLs.
try:
    import torch # type: ignore
    torch_lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
    if os.path.exists(torch_lib):
        os.add_dll_directory(torch_lib) # type: ignore
        print(f"Linked CUDA DLLs from: {torch_lib}")
except Exception:
    pass

import onnxruntime as ort # type: ignore

class FaceDetector:
    def __init__(self, det_model_path="models/det_2.5g.onnx", rec_model_path="models/rec_model.onnx"):
        self.det_model_path = det_model_path
        self.rec_model_path = rec_model_path
        
        if not os.path.exists(det_model_path) or not os.path.exists(rec_model_path):
            raise FileNotFoundError(f"Missing models in {os.path.dirname(det_model_path)}. Please ensure {det_model_path} and {rec_model_path} exist.")

        self.providers = ['CPUExecutionProvider']
        
        # Check available providers and attempt to use CUDA if available
        available_providers = ort.get_available_providers()
        
        if 'CUDAExecutionProvider' in available_providers:
            self.providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            print("INFO: CUDA not found. Using CPU.")
            
        self.det_session = ort.InferenceSession(det_model_path, providers=self.providers)
        self.rec_session = ort.InferenceSession(rec_model_path, providers=self.providers)
        
        # Verify which provider was actually used
        det_active = self.det_session.get_providers()
        if 'CUDAExecutionProvider' in det_active:
            print("GPU Acceleration: ACTIVE (CUDA)")
        else:
            print("GPU Acceleration: INACTIVE (CPU)")
        
        self.input_size = (640, 640)
        self.conf_threshold = 0.5
        self.nms_threshold = 0.4
        
        # Initialize attributes before calling _init_anchors to satisfy IDE linter
        self.strides = []
        self.anchor_grids = []
        
        # SCRFD 
        self._init_anchors()

    def _init_anchors(self):
        self.strides = [8, 16, 32]
        self.anchor_grids = []
        for stride in self.strides:
            h, w = self.input_size[0] // stride, self.input_size[1] // stride
            anchor_grid = np.meshgrid(np.arange(w), np.arange(h))
            anchor_grid = np.stack(anchor_grid, axis=-1).reshape(-1, 2)
            self.anchor_grids.append(anchor_grid * stride)

    def detect(self, img):
        h, w, _ = img.shape
        scale_x = w / self.input_size[1]
        scale_y = h / self.input_size[0]
        
        blob = cv2.dnn.blobFromImage(img, 1.0/128, self.input_size, (127.5, 127.5, 127.5), swapRB=True)
        outputs = self.det_session.run(None, {self.det_session.get_inputs()[0].name: blob})
        
        # SCRFD outputs: [score_8, score_16, score_32, bbox_8, bbox_16, bbox_32, kps_8, kps_16, kps_32]
        all_bboxes, all_scores, all_kps = [], [], []
        
        for i, stride in enumerate(self.strides):
            scores = outputs[i].flatten()
            bboxes = outputs[i + 3]
            kps = outputs[i + 6]
            centers = self.anchor_grids[i]
            
            # Determine how many anchors per point (e.g., index 1631 in 1600 size means 2 anchors)
            num_anchors = scores.shape[0] // centers.shape[0]
            
            # Filter by confidence
            idx = np.where(scores > self.conf_threshold)[0]
            for j in idx:
                # Map flattened index j to center index
                center_idx = j // num_anchors
                cx, cy = centers[center_idx]
                
                # Bbox decoding
                d_x1, d_y1, d_x2, d_y2 = bboxes[j]
                x1 = (cx - d_x1 * stride) * scale_x
                y1 = (cy - d_y1 * stride) * scale_y
                x2 = (cx + d_x2 * stride) * scale_x
                y2 = (cy + d_y2 * stride) * scale_y
                
                # KPS decoding
                kp = kps[j].reshape(-1, 2)
                kp_res = np.zeros_like(kp)
                kp_res[:, 0] = (cx + kp[:, 0] * stride) * scale_x
                kp_res[:, 1] = (cy + kp[:, 1] * stride) * scale_y
                
                all_bboxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
                all_scores.append(float(scores[j]))
                all_kps.append(kp_res)

        if not all_bboxes: return []
        
        # NMS
        indices = cv2.dnn.NMSBoxes(all_bboxes, all_scores, self.conf_threshold, self.nms_threshold)
        
        results = []
        if len(indices) > 0:
            for i in indices.flatten():
                # Re-convert [x, y, w, h] to [x1, y1, x2, y2] for the result dict
                x, y, w_box, h_box = all_bboxes[i]
                bbox = [x, y, x + w_box, y + h_box]
                kp = all_kps[i]
                
                # Alignment
                aligned_face = self._align_face(img, kp)
                embedding = self.get_embedding(aligned_face)
                pose = self.get_pose(kp)
                
                results.append({
                    'bbox': bbox,
                    'kps': kp,
                    'embedding': embedding,
                    'pose': pose
                })
        return results

    def _align_face(self, img, kps):
        """Standard ArcFace alignment using 5 points"""
        dst = np.array([
            [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
            [41.5493, 92.3655], [70.7299, 92.2041]
        ], dtype=np.float32)
        tform = cv2.estimateAffinePartial2D(kps, dst)[0]
        return cv2.warpAffine(img, tform, (112, 112))

    def get_embedding(self, face_img):
        blob = cv2.dnn.blobFromImage(face_img, 1.0/127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        embedding = self.rec_session.run(None, {self.rec_session.get_inputs()[0].name: blob})[0]
        return embedding.flatten() / np.linalg.norm(embedding)

    def get_pose(self, kps):
        # Simplified yaw estimation from landmarks
        # kps: [L_eye, R_eye, Nose, L_mouth, R_mouth]
        l_eye, r_eye, nose = kps[0], kps[1], kps[2]
        d1 = np.linalg.norm(l_eye - nose)
        d2 = np.linalg.norm(r_eye - nose)
        return {"yaw": (d1 - d2) / (d1 + d2) * 90}

if __name__ == "__main__":
    print("ArcFace Real Detector implementation ready.")
