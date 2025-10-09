import base64
import json
import tempfile
from fastapi.responses import JSONResponse
import requests
from fastapi import FastAPI, HTTPException, Request, UploadFile
from dotenv import load_dotenv
import time
import os
from service import ResponseFormatter, ConfigGetterService, PoseInferenceService, FeatureExtractor
from router.model import ModelRouter
import logging
from exception import AppException
from model import ClassifierModel, YoloPoseModel
# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')



class ApiApp:
    def __init__(self, response_formatter: ResponseFormatter, model_router: ModelRouter, config_getter: ConfigGetterService):
        assert response_formatter is not None, "ResponseFormatter must be provided"
        assert model_router is not None, "ModelRouter must be provided"
        assert config_getter is not None, "ConfigGetter must be provided"
        
        self.response_formatter = response_formatter
        self.model_router = model_router

        self.app = FastAPI(title=config_getter.get("app.name"),
                           version=config_getter.get("app.version"),
                           description=config_getter.get("app.description"),
        )
        self.add_global_response_formatter()
        self.setup_routes()

    def add_global_response_formatter(self):
        @self.app.middleware("http")
        async def format_response(request: Request, call_next):
            try:
                # Run the request and capture the response
                response = await call_next(request)
            except Exception as e:
                # Handle unhandled exceptions globally
                formatted = self.response_formatter.send_error("Error Occured")
                logging.error(f"Error occurred: {e}")
                return JSONResponse(content=formatted, status_code=500)
            except AppException as ae:
                formatted = self.response_formatter.send_error(ae.message)
                logging.info(f"AppException: {ae.status_code} - {ae.message}")
                return JSONResponse(content=formatted, status_code=ae.status_code)
            # Skip if content type is not JSON (e.g., file/image)
            if not response.headers.get("content-type", "").startswith("application/json"):
                return response

            # Extract body content safely
            response_body = b""
            async for chunk in response.body_iterator:
                response_body += chunk

            try:
                data = json.loads(response_body)
            except Exception:
                data = response_body.decode("utf-8") if response_body else None

            if isinstance(data, dict) and {"status", "data"}.issubset(data.keys()):
                formatted = data
            else:
                formatted = self.response_formatter.send_ok(data)

            return JSONResponse(content=formatted, status_code=response.status_code)


    def setup_routes(self):
        @self.app.get("/")
        async def read_root():
            return {"message": config_getter.get("app.root_message")}

        @self.app.get("/health")
        async def health_check():
            return {"status": "running"}
    

        self.app.include_router(self.model_router.router, prefix="/api/v1/model", tags=config_getter.get("app.tags"))
            



if __name__ == "__main__":
    load_dotenv()
    config_getter = ConfigGetterService(env=os.environ.get("ENV", "test"))
    device = os.environ.get("DEVICE")

    response_formatter = ResponseFormatter()

    pose_model = YoloPoseModel(
        weights_path=config_getter.get("model.pose_model.weights_path"), 
        device=device,
        conf_thres=float(config_getter.get("model.pose_model.conf_thres")),
        iou_thres=float(config_getter.get("model.pose_model.iou_thres"))
    )

    pose_classifier_model = ClassifierModel(
        input_dim=int(config_getter.get("model.pose_classification.input_size")),
        weights_path=config_getter.get("model.pose_classification.weights_path")
    )
    pose_inference_service = PoseInferenceService(
        model=pose_classifier_model.get_model(),
        threshold=float(config_getter.get("model.pose_classification.threshold")),
        device=device
    )


    feature_extractor = FeatureExtractor()

    model_router = ModelRouter(
        response_formatter=response_formatter,
        config=config_getter,
        pose_inference_service=pose_inference_service,
        feature_extractor=feature_extractor,
        yolo_pose_model=pose_model
    )
    app = ApiApp(
        response_formatter=response_formatter,
        model_router=model_router,
        config_getter=config_getter
    ).app


    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)