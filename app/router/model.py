import base64
import numpy as np
import cv2
from model import YoloPoseModel
from service import ConfigGetterService, ResponseFormatter, FeatureExtractor, PoseInferenceService
from service.poseinference import PoseInferenceService
from fastapi import APIRouter, Request
import logging
from schema.model import BatchRequest

class ModelRouter():
    def __init__(self, response_formatter:ResponseFormatter, config:ConfigGetterService, yolo_pose_model:YoloPoseModel, pose_inference_service:PoseInferenceService, feature_extractor:FeatureExtractor):
        assert response_formatter is not None, "ResponseFormatter must be provided"
        assert pose_inference_service is not None, "Pose Inference Service must be provided"
        assert yolo_pose_model is not None, "YOLO pose model must be provided"
        assert config is not None, "Config must be provided"
        assert feature_extractor is not None, "FeatureExtractor must be provided"

        self.response_formatter = response_formatter
        self.pose_inference_service = pose_inference_service
        self.feature_extractor = feature_extractor
        self.yolo_pose_model = yolo_pose_model
        self.router = APIRouter()
        self.config = config
        self.classes = config.get("model.pose_classification.class_names")
        self.setup_routes()
    
    def get_class_name(self, class_id:int):
        if self.classes and class_id:
            return self.classes[class_id]
        return "Unknown"
    
    def setup_routes(self):
        @self.router.post("/predict/")
        async def batch_predict(request: BatchRequest):
            results = []
            for image in request.images:
                # Decode the Base64 image
                decoded_image = base64.b64decode(image.data)
                # Convert binary data to a NumPy array
                nparr = np.frombuffer(decoded_image, np.uint8)

                # Decode the NumPy array into an image
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                output = self.yolo_pose_model.predict(img)
                
                if output[0].keypoints is not None and len(output[0].keypoints) > 0:
                    keypoints_list = output[0].keypoints.cpu().numpy()  
                    bboxes = output[0].boxes.xyxy.cpu().numpy() 

                    for keypoints, bbox in zip(keypoints_list, bboxes):
                        features = self.feature_extractor.vectorise(bbox, keypoints)
                        if features is not None:
                            pred, prob = self.pose_inference_service.inference(features)
                            class_name = self.get_class_name(pred)
                            
                            results.append({
                                "pred": pred,
                                "class": class_name,
                                "prob": prob,
                                "bbox": bbox.tolist()
                            })

            return {"batch_results": results}