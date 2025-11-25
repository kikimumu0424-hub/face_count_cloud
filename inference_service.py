import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import io
import os
import boto3 # S3を使用するため、boto3が必要です

# ----------------------------------------------------------------------
# Configuration Settings (設定)
# ----------------------------------------------------------------------
# The number of classes to predict (0 to 10 people, so 11 classes)
NUM_CLASSES = 11 

# S3 Configuration (S3設定)
# The existing S3 bucket name (based on user's image confirmation)
S3_BUCKET_NAME = "yolov5-face-models-320708866825"
# The key (path) of the model file in the S3 bucket. Assuming root of the bucket.
S3_MODEL_KEY = "resnet_face_count_final.pth" 
# Local path to temporarily save the downloaded model
LOCAL_MODEL_PATH = "/tmp/resnet_face_count_final.pth" 

# Device configuration (Use GPU if available, otherwise CPU)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Global variables to hold the model instance
MODEL = None 
MODEL_LOADED = False

# ----------------------------------------------------------------------
# Model Definition (モデル定義)
# ----------------------------------------------------------------------
class ResNetFaceCount(nn.Module):
    """
    Defines the ResNet model structure for face counting.
    This definition must exactly match the model used for training.
    """
    def __init__(self, num_classes=NUM_CLASSES):
        super(ResNetFaceCount, self).__init__()
        # Initialize ResNet-50 without pre-trained weights
        self.base_model = models.resnet50(weights=None)
        # Get the number of input features for the final fully connected layer
        num_ftrs = self.base_model.fc.in_features
        # Replace the final layer with a new one for classification (11 classes: 0 to 10 people)
        self.base_model.fc = nn.Linear(num_ftrs, num_classes)
        
    def forward(self, x):
        return self.base_model(x)

# ----------------------------------------------------------------------
# Model Loading Function (S3からのモデルロード)
# ----------------------------------------------------------------------
def load_model():
    """
    Downloads the model file from S3 and loads it as a PyTorch model.
    """
    global MODEL, MODEL_LOADED
    
    if MODEL_LOADED:
        return MODEL
        
    print("Attempting to load model from S3...")
    
    # 1. Download model from S3
    try:
        # NOTE: boto3 uses environment variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY) 
        # or IAM roles configured for the environment to authenticate.
        s3 = boto3.client('s3')
        print(f"Downloading {S3_MODEL_KEY} from bucket {S3_BUCKET_NAME} to {LOCAL_MODEL_PATH}...")
        s3.download_file(S3_BUCKET_NAME, S3_MODEL_KEY, LOCAL_MODEL_PATH)
        print("✅ Download successful.")
    except Exception as e:
        print(f"❌ Error downloading model from S3: {e}")
        # Please check S3 credentials, bucket/key names, and permissions.
        return None
        
    # 2. Define the model structure
    model = ResNetFaceCount(num_classes=NUM_CLASSES)
    model.to(device)
    
    # 3. Load weights from the locally downloaded file
    try:
        # Specify the device for loading the weights
        state_dict = torch.load(LOCAL_MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict)
        model.eval() # Set to evaluation mode
        
        MODEL = model
        MODEL_LOADED = True
        print("✅ Model loaded successfully from downloaded file.")
        
        # Optionally remove the temporary file after loading
        os.remove(LOCAL_MODEL_PATH)
        
    except Exception as e:
        print(f"❌ Error loading model state dict: {e}")
        MODEL = None

    return MODEL

# ----------------------------------------------------------------------
# Image Preprocessing Function (画像の前処理)
# ----------------------------------------------------------------------
# Define the standard image transformation pipeline for PyTorch
transform = transforms.Compose([
    transforms.Resize(256),          # Resize image to 256x256
    transforms.CenterCrop(224),      # Center crop to 224x224 (ResNet standard)
    transforms.ToTensor(),           # Convert to PyTorch Tensor
    transforms.Normalize(           # Normalize (ResNet standard values)
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def preprocess_image(image_file_bytes: bytes) -> torch.Tensor:
    """
    Preprocesses the image byte stream into a tensor suitable for model input.
    """
    # Open byte stream as PIL Image and convert to RGB
    image = Image.open(io.BytesIO(image_file_bytes)).convert('RGB')
    # Apply the defined transformations
    tensor = transform(image)
    # Add batch dimension [C, H, W] -> [B, C, H, W]
    return tensor.unsqueeze(0).to(device)

# ----------------------------------------------------------------------
# Inference Execution Function (推論実行)
# ----------------------------------------------------------------------
def predict_face_count(image_file_bytes: bytes):
    """
    Receives image bytes, executes face count prediction, and returns the result.
    """
    # Ensure the model is loaded
    model = load_model()
    if model is None:
        # Return an error if the model failed to load
        return {"error": "Model failed to load. Check S3 connection/file path and permissions."}, 0
        
    # Preprocess the image
    input_tensor = preprocess_image(image_file_bytes)
    
    # Inference (no gradient calculation needed)
    with torch.no_grad():
        output = model(input_tensor)
        
    # Convert logits to probabilities (softmax)
    probabilities = torch.softmax(output, dim=1).squeeze().cpu().numpy()
    
    # The predicted count is the index with the maximum probability
    predicted_count = int(np.argmax(probabilities))
    
    # List of prediction results (probabilities for 0 to 10 people)
    probability_list = [float(p) for p in probabilities]
    
    return {
        "probabilities": probability_list,
        "prediction": predicted_count
    }