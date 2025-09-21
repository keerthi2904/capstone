import tensorflow as tf
# Use direct tf import instead of specific preprocessing import
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import cv2
from pathlib import Path

class ThermalDataPipeline:
    def __init__(self, config):
        self.config = config
        self.image_size = config.IMAGE_SIZE
        self.batch_size = config.BATCH_SIZE
        
    def load_data_paths(self, data_dir):
        """Load image paths and labels from directory structure"""
        image_paths = []
        labels = []
        
        for class_name in ['benign', 'malignant']:
            class_dir = Path(data_dir) / class_name
            if not class_dir.exists():
                raise ValueError(f"Directory {class_dir} does not exist!")
            
            extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
            for ext in extensions:
                for img_path in class_dir.glob(ext):
                    image_paths.append(str(img_path))
                    labels.append(1 if class_name == 'malignant' else 0)
        
        print(f"Found {len(image_paths)} images:")
        unique, counts = np.unique(labels, return_counts=True)
        label_names = ['benign', 'malignant']
        for i, (label, count) in enumerate(zip(unique, counts)):
            print(f"  {label_names[i]}: {count} images")
        
        return np.array(image_paths), np.array(labels)
    
    def preprocess_image(self, image_path, label):
        """Preprocess single image for thermal analysis"""
        image = tf.io.read_file(image_path)
        image = tf.image.decode_image(image, channels=3, dtype=tf.uint8)
        image = tf.image.resize(image, self.image_size)
        image = tf.cast(image, tf.float32) / 255.0
        return image, label
    
    def augment_image(self, image, label):
        """Apply thermal-specific augmentations"""
        # Random horizontal flip
        image = tf.image.random_flip_left_right(image)
        
        # Random rotation using rot90
        if tf.random.uniform([]) > 0.7:
            k = tf.random.uniform([], 0, 4, dtype=tf.int32)
            image = tf.image.rot90(image, k=k)
        
        # Random brightness (important for thermal images)
        image = tf.image.random_brightness(image, 0.2)
        
        # Random contrast
        image = tf.image.random_contrast(image, 0.8, 1.2)
        
        # Random saturation
        image = tf.image.random_saturation(image, 0.8, 1.2)
        
        # Add noise
        noise = tf.random.normal(tf.shape(image), 0.0, 0.02)
        image = tf.clip_by_value(image + noise, 0.0, 1.0)
        
        # Random zoom
        if tf.random.uniform([]) > 0.7:
            crop_size = tf.random.uniform([], 0.8, 1.0)
            height = tf.cast(tf.cast(self.image_size[0], tf.float32) * crop_size, tf.int32)
            width = tf.cast(tf.cast(self.image_size[1], tf.float32) * crop_size, tf.int32)
            
            image = tf.image.random_crop(image, [height, width, 3])
            image = tf.image.resize(image, self.image_size)
        
        return image, label
    
    def create_dataset(self, image_paths, labels, is_training=False):
        """Create TensorFlow dataset"""
        dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
        
        dataset = dataset.map(
            self.preprocess_image,
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        if is_training:
            dataset = dataset.map(
                self.augment_image,
                num_parallel_calls=tf.data.AUTOTUNE
            )
        
        if is_training:
            dataset = dataset.shuffle(buffer_size=1000)
        
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    def create_keras_generators(self, data_dir):
        """Alternative method using tf.keras.utils.image_dataset_from_directory"""
        try:
            # Modern TensorFlow approach
            train_dataset = tf.keras.utils.image_dataset_from_directory(
                data_dir,
                validation_split=0.2,
                subset="training",
                seed=42,
                image_size=self.image_size,
                batch_size=self.batch_size,
                label_mode='categorical'
            )
            
            val_dataset = tf.keras.utils.image_dataset_from_directory(
                data_dir,
                validation_split=0.2,
                subset="validation",
                seed=42,
                image_size=self.image_size,
                batch_size=self.batch_size,
                label_mode='categorical'
            )
            
            # Normalize pixel values
            normalization_layer = tf.keras.layers.Rescaling(1./255)
            train_dataset = train_dataset.map(lambda x, y: (normalization_layer(x), y))
            val_dataset = val_dataset.map(lambda x, y: (normalization_layer(x), y))
            
            # Add augmentation to training dataset
            data_augmentation = tf.keras.Sequential([
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.1),
                tf.keras.layers.RandomZoom(0.1),
                tf.keras.layers.RandomContrast(0.2),
                tf.keras.layers.RandomBrightness(0.2)
            ])
            
            train_dataset = train_dataset.map(
                lambda x, y: (data_augmentation(x, training=True), y),
                num_parallel_calls=tf.data.AUTOTUNE
            )
            
            # Performance optimization
            train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
            val_dataset = val_dataset.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
            
            print(f"Modern TensorFlow datasets created successfully")
            
            return train_dataset, val_dataset
            
        except Exception as e:
            print(f"Modern dataset creation failed: {e}")
            # Fallback to older method if available
            return self.create_legacy_generators(data_dir)
    
    def create_legacy_generators(self, data_dir):
        """Fallback method using legacy ImageDataGenerator"""
        try:
            # Try to use legacy preprocessing
            ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator
            
            train_datagen = ImageDataGenerator(
                rescale=1./255,
                rotation_range=15,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.1,
                zoom_range=0.2,
                horizontal_flip=True,
                fill_mode='nearest',
                validation_split=0.2
            )
            
            val_datagen = ImageDataGenerator(
                rescale=1./255,
                validation_split=0.2
            )
            
            train_generator = train_datagen.flow_from_directory(
                data_dir,
                target_size=self.image_size,
                batch_size=self.batch_size,
                class_mode='categorical',
                subset='training',
                shuffle=True
            )
            
            val_generator = val_datagen.flow_from_directory(
                data_dir,
                target_size=self.image_size,
                batch_size=self.batch_size,
                class_mode='categorical',
                subset='validation',
                shuffle=False
            )
            
            return train_generator, val_generator
            
        except AttributeError:
            raise ImportError("Neither modern nor legacy image preprocessing methods are available.")
    
    def prepare_data_splits(self, data_dir):
        """Prepare train, validation, and test splits"""
        try:
            print("Using modern TensorFlow image utilities...")
            train_dataset, val_dataset = self.create_keras_generators(data_dir)
            
            print(f"Data datasets created successfully")
            # For test, we'll use validation dataset (you can modify this)
            test_dataset = val_dataset
            
            return train_dataset, val_dataset, test_dataset
            
        except Exception as e:
            print(f"Modern approach failed: {e}")
            print("Falling back to custom tf.data pipeline...")
            
            # Custom approach
            image_paths, labels = self.load_data_paths(data_dir)
            labels_categorical = tf.keras.utils.to_categorical(labels, 2)
            
            X_temp, X_test, y_temp, y_test = train_test_split(
                image_paths, labels_categorical,
                test_size=self.config.TEST_SPLIT,
                stratify=labels,
                random_state=42
            )
            
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp,
                test_size=self.config.VALIDATION_SPLIT,
                stratify=y_temp.argmax(axis=1),
                random_state=42
            )
            
            print(f"Data splits:")
            print(f"  Training: {len(X_train)} samples")
            print(f"  Validation: {len(X_val)} samples")
            print(f"  Test: {len(X_test)} samples")
            
            train_dataset = self.create_dataset(X_train, y_train, is_training=True)
            val_dataset = self.create_dataset(X_val, y_val, is_training=False)
            test_dataset = self.create_dataset(X_test, y_test, is_training=False)
            
            return train_dataset, val_dataset, test_dataset