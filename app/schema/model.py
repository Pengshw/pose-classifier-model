from typing import List
from pydantic import BaseModel

# Request model to accept Base64 images
class ImageData(BaseModel):
    filename: str  # Name of the image
    data: str      # Base64-encoded image string

class BatchRequest(BaseModel):  
    images: List[ImageData]
