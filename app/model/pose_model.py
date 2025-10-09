from ultralytics import YOLO
import logging

class YoloPoseModel:
    def __init__(self, weights_path, device="cpu", target_classes=None, conf_thres=0.25, iou_thres=0.45):
        assert weights_path is not None, "Weights path must be provided"
        assert device in ["cpu", "cuda"], "Device must be either 'cpu' or 'cuda'"
        assert conf_thres >= 0 and conf_thres <= 1, "Confidence threshold must be between 0 and 1"
        assert iou_thres >= 0 and iou_thres <= 1, "IOU threshold must be between 0 and 1"
        
        logging.info(f"Loading YOLO Pose model from {weights_path} on device {device}, with conf_thres={conf_thres}, iou_thres={iou_thres}")
        self.model = YOLO(weights_path).to(device)
        self.target_classes = target_classes
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

    def predict(self, image):
        return self.model.predict(image, classes=self.target_classes, conf=self.conf_thres, iou=self.iou_thres)

