import asyncio
import os
import logging
import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from io import BytesIO
import random
import boto3
from botocore.exceptions import ClientError, NoCredentialsError
from torchvision import transforms

# Logger setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment variables
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "your-s3-bucket-name")
MODEL_S3_KEY = os.getenv("MODEL_S3_KEY", "face_count_model.pth")
MODEL_LOCAL_PATH = "/tmp/face_count_model.pth"

# Global variables
model = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
is_model_dummy = False # Track if the loaded model is a dummy

# --- UTILS FUNCTIONS ---

async def download_model_from_s3(bucket_name: str, key: str, local_path: str):
    """Asynchronously downloads the model file from S3."""
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _sync_download, bucket_name, key, local_path)

def _has_aws_credentials():
    """Checks for presence of AWS credentials environment variables."""
    # Note: AWS CLI setup or IAM role configuration might also provide credentials
    return os.getenv("AWS_ACCESS_KEY_ID") is not None and os.getenv("AWS_SECRET_ACCESS_KEY") is not None

def _sync_download(bucket_name: str, key: str, local_path: str):
    """Synchronous function to download file from S3 using boto3."""
    global is_model_dummy
    
    def generate_dummy_model(path):
        """Generates a JIT compatible dummy model."""
        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                # Assuming 6 classes for face count (0 to 5)
                # The input size must match the flattened size of the 3x224x224 tensor
                self.linear = nn.Linear(3 * 224 * 224, 6) 
                
            def forward(self, x):
                # Flatten the input tensor except the batch dimension
                x = x.flatten(start_dim=1)
                return self.linear(x)
        
        dummy_model = DummyModel()
        dummy_input = torch.randn(1, 3, 224, 224) 
        try:
            # Trace the model to make it compatible with torch.jit.load
            dummy_script = torch.jit.trace(dummy_model, dummy_input)
            torch.jit.save(dummy_script, path)
            logger.warning(f"Dummy model file generated at {path}.")
            return True # Dummy generated
        except Exception as e:
            logger.error(f"Failed to generate JIT dummy model: {e}", exc_info=True)
            return False # Dummy generation failed

    is_model_dummy = False # Assume real model download until failed

    if not _has_aws_credentials():
        logger.warning("AWS credentials not found. Skipping S3 access and generating dummy model.")
        if generate_dummy_model(local_path):
            is_model_dummy = True
        return

    try:
        s3 = boto3.client('s3')
        
        try:
            s3.download_file(bucket_name, key, local_path)
            if not os.path.exists(local_path) or os.path.getsize(local_path) == 0:
                raise FileNotFoundError(f"Downloaded S3 file {local_path} is empty or missing.")
            
            logger.info(f"Successfully downloaded model {key} from S3.")
            
        except (NoCredentialsError, ClientError, FileNotFoundError) as e:
            logger.warning(f"S3 download failed ({type(e).__name__}): {e}. Attempting to generate dummy model.", exc_info=True)
            if generate_dummy_model(local_path):
                is_model_dummy = True
            
            if isinstance(e, ClientError) and e.response['Error']['Code'] not in ['404', 'AccessDenied']:
                # Re-raise serious client errors other than 404 or AccessDenied
                raise RuntimeError(f"S3 Download Error: {e}")

    except Exception as e:
        logger.error(f"Unexpected error during S3 operation: {e}", exc_info=True)
        # Final fallback: ensure a dummy model is attempted
        if not os.path.exists(local_path) and generate_dummy_model(local_path):
            is_model_dummy = True


def process_image_and_predict(model: nn.Module, image: Image.Image, device: torch.device) -> dict:
    """
    Preprocesses the image, runs inference, and post-processes the result.
    """
    global is_model_dummy
    
    # Preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    tensor = transform(image).unsqueeze(0).to(device)
    
    face_count = 0
    probabilities = [0.0] * 6 # Initialize probabilities
    is_dummy_result = is_model_dummy # Start with the model's status

    # Inference execution
    with torch.no_grad():
        if model:
            try:
                # =======================================================
                # ***** 🔑 ここに実際の推論ロジックを記述します 🔑 *****
                # =======================================================
                
                output = model(tensor)
                
                # Check output size (assuming 6 classes for counts 0 through 5)
                if output.shape[1] == 6:
                    # Apply Softmax to get probabilities
                    probabilities_tensor = torch.softmax(output, dim=1).squeeze()
                    probabilities = probabilities_tensor.tolist()
                    
                    # Get predicted class (0-5)
                    predicted_class = torch.argmax(output, dim=1).item()
                    face_count = predicted_class
                    
                else:
                    logger.error(f"Model output shape ({output.shape}) is unexpected. Falling back to random values.")
                    face_count = random.randint(0, 5)
                    probabilities = [random.random() for _ in range(6)]
                    is_dummy_result = True
                    
                # =======================================================
                
            except Exception as e:
                logger.error(f"Error during model inference: {e}. Falling back to random values.", exc_info=True)
                face_count = random.randint(0, 5)
                probabilities = [random.random() for _ in range(6)]
                is_dummy_result = True
        else:
            # Model completely failed to load (model is None)
            logger.warning("Model not loaded (model is None). Returning dummy random values.")
            face_count = random.randint(0, 5)
            probabilities = [random.random() for _ in range(6)]
            is_dummy_result = True # This covers the case where the dummy model generation failed too.
            
    logger.info(f"Final inference result: Face Count={face_count}, Dummy Status={is_dummy_result}")
    
    return {
        "prediction": face_count,
        "probabilities": probabilities,
        "is_dummy": is_dummy_result
    }

# --- FastAPI APPLICATION ---

app = FastAPI(
    title="Face Count Prediction API",
    description="AI service to predict the number of people in an uploaded image."
)

@app.on_event("startup")
async def startup_event():
    """
    On startup, attempts to download and load the model.
    """
    global model, is_model_dummy
    
    logger.info(f"Startup event initiated. Device: {device}")

    try:
        # 1. Download model from S3 / Generate dummy model (sets is_model_dummy)
        await download_model_from_s3(S3_BUCKET_NAME, MODEL_S3_KEY, MODEL_LOCAL_PATH)
        logger.info(f"Model file download/generation complete.")

        # 2. Attempt to load the model
        if os.path.exists(MODEL_LOCAL_PATH):
            try:
                # Load the model (either real or dummy JIT trace)
                loaded_model = torch.jit.load(MODEL_LOCAL_PATH, map_location=device)
                loaded_model.eval() 
                model = loaded_model 
                logger.info("Model loaded and set to evaluation mode.")
                if is_model_dummy:
                    logger.warning("Loaded a DUMMY model for inference testing.")
            except Exception as e:
                logger.error(f"Fatal error during model loading: '{e}'. Inference will return dummy results.", exc_info=True)
                model = None # Ensure model is None if loading failed

    except Exception as e:
        logger.error(f"Unexpected error during startup process: {e}", exc_info=True)


@app.get("/")
def read_root():
    """Health check endpoint"""
    return {"status": "Server is running (FastAPI)", 
            "model_loaded": model is not None,
            "is_dummy_model": is_model_dummy}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Receives an image file and executes face count prediction.
    """
    
    # 1. File type check
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a JPEG or PNG image."
        )

    try:
        # 2. Read image file and convert to PIL Image object
        image_bytes = await file.read()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        
        # 3. Execute prediction service
        logger.info(f"Received file: {file.filename}. Starting prediction.")
        
        result = process_image_and_predict(model, image, device)
        
        # 4. Return results
        predicted_count = result["prediction"]
        message_suffix = " (Dummy Result - Model Fallback)" if result.get("is_dummy") else ""

        message = f"Prediction complete. Predicted count: {predicted_count}{message_suffix}"
        
        logger.info(f"Prediction successful. Predicted count: {predicted_count}{message_suffix}")

        return JSONResponse(content={
            "filename": file.filename,
            "predicted_count": predicted_count,
            # Round probabilities for cleaner JSON output
            "probabilities": [round(p, 4) for p in result["probabilities"]], 
            "message": message
        })

    except Exception as e:
        logger.error(f"An unexpected error occurred during prediction: {e}", exc_info=True)
        # Return a detailed error message to the user
        raise HTTPException(status_code=500, detail=f"Unexpected error during prediction: {e}")