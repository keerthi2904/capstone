import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import matplotlib.pyplot as plt

class ModelTrainer:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.history = None
        
    def compile_model(self):
        """Compile the model with appropriate loss and metrics"""
        self.model.compile(
            optimizer=tf.keras.optimizers.AdamW(
                learning_rate=self.config.LEARNING_RATE,
                weight_decay=1e-5
            ),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
    def calculate_class_weights(self, train_dataset):
        """Calculate class weights for imbalanced dataset"""
        print("Calculating class weights...")
        
        labels = []
        for _, batch_labels in train_dataset:
            labels.extend(np.argmax(batch_labels.numpy(), axis=1))
        
        labels = np.array(labels)
        classes = np.unique(labels)
        
        class_weights = compute_class_weight(
            'balanced',
            classes=classes,
            y=labels
        )
        
        class_weight_dict = dict(zip(classes, class_weights))
        print(f"Class weights: {class_weight_dict}")
        
        return class_weight_dict
    
    def setup_callbacks(self):
        """Setup training callbacks"""
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=self.config.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=self.config.REDUCE_LR_PATIENCE,
                min_lr=1e-7,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                str(self.config.MODELS_DIR / 'best_hybrid_model.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            ),
            tf.keras.callbacks.CSVLogger(
                str(self.config.RESULTS_DIR / 'training_log.csv')
            )
        ]
        
        return callbacks
    
    def train(self, train_dataset, val_dataset, use_class_weights=True):
        """Train the model"""
        print("Starting model training...")
        
        self.compile_model()
        
        class_weights = None
        if use_class_weights:
            class_weights = self.calculate_class_weights(train_dataset)
        
        callbacks = self.setup_callbacks()
        
        print("\nModel Summary:")
        self.model.summary()
        
        print(f"\nTraining for maximum {self.config.EPOCHS} epochs...")
        self.history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=self.config.EPOCHS,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        
        print("Training completed!")
        return self.history
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available!")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Training')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision
        if 'precision' in self.history.history:
            axes[1, 0].plot(self.history.history['precision'], label='Training')
            axes[1, 0].plot(self.history.history['val_precision'], label='Validation')
            axes[1, 0].set_title('Model Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Recall
        if 'recall' in self.history.history:
            axes[1, 1].plot(self.history.history['recall'], label='Training')
            axes[1, 1].plot(self.history.history['val_recall'], label='Validation')
            axes[1, 1].set_title('Model Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(str(self.config.RESULTS_DIR / 'training_history.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()
