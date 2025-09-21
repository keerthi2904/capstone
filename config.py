import os
from pathlib import Path

class Config:
    # Data paths
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    MODELS_DIR = BASE_DIR / "models"
    RESULTS_DIR = BASE_DIR / "results"
    
    # Model parameters
    IMAGE_SIZE = (224, 224)
    BATCH_SIZE = 16
    EPOCHS = 100
    LEARNING_RATE = 5e-5
    
    # Model architecture
    CNN_FEATURE_DIM = 256
    VIT_EMBED_DIM = 768
    VIT_NUM_LAYERS = 2
    VIT_NUM_HEADS = 12
    VIT_PATCH_SIZE = 16
    
    # Training parameters
    VALIDATION_SPLIT = 0.2
    TEST_SPLIT = 0.1
    EARLY_STOPPING_PATIENCE = 10
    REDUCE_LR_PATIENCE = 8

    DROPOUT_RATE=0.5
    
    # Data augmentation
    ROTATION_RANGE = 20
    WIDTH_SHIFT_RANGE = 0.2
    HEIGHT_SHIFT_RANGE = 0.2
    ZOOM_RANGE = 0.2
    
    # Create directories
    @classmethod
    def create_directories(cls):
        for dir_path in [cls.DATA_DIR, cls.PROCESSED_DATA_DIR, cls.MODELS_DIR, cls.RESULTS_DIR]:
            dir_path.mkdir(parents=True, exist_ok=True)