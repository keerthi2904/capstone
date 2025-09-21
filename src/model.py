import tensorflow as tf
import numpy as np

class SimpleCNNExtractor(tf.keras.layers.Layer):
    def __init__(self, feature_dim=512, **kwargs):
        super().__init__(**kwargs)
        self.feature_dim = feature_dim
        
        self.conv_layers = tf.keras.Sequential([
            # Block 1
            tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(2),
            
            # Block 2
            tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(2),
            
            # Block 3
            tf.keras.layers.Conv2D(128, 3, activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(2),
            
            # Block 4
            tf.keras.layers.Conv2D(256, 3, activation='relu', padding='same'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(2),
            
            # Global pooling
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(feature_dim, activation='relu')
        ])
        
    def call(self, inputs, training=None):
        return self.conv_layers(inputs, training=training)

class SimpleViTExtractor(tf.keras.layers.Layer):
    def __init__(self, embed_dim=512, num_heads=8, num_layers=4, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.patch_size = 16
        
        # Patch embedding
        self.patch_conv = tf.keras.layers.Conv2D(
            embed_dim, self.patch_size, strides=self.patch_size, padding='valid'
        )
        
        # Transformer blocks
        self.attention_blocks = []
        for _ in range(num_layers):
            self.attention_blocks.append(
                tf.keras.layers.MultiHeadAttention(
                    num_heads=num_heads,
                    key_dim=embed_dim // num_heads
                )
            )
        
        self.layer_norms = [
            tf.keras.layers.LayerNormalization() 
            for _ in range(num_layers * 2)
        ]
        
        self.mlp_blocks = []
        for _ in range(num_layers):
            self.mlp_blocks.append(
                tf.keras.Sequential([
                    tf.keras.layers.Dense(embed_dim * 2, activation='gelu'),
                    tf.keras.layers.Dropout(0.1),
                    tf.keras.layers.Dense(embed_dim)
                ])
            )
        
        self.global_pool = tf.keras.layers.GlobalAveragePooling1D()
        
    def call(self, inputs, training=None):
        # Create patches
        patches = self.patch_conv(inputs)  # (batch, H/16, W/16, embed_dim)
        batch_size = tf.shape(patches)[0]
        patches = tf.reshape(patches, [batch_size, -1, self.embed_dim])  # (batch, num_patches, embed_dim)
        
        # Apply transformer blocks
        x = patches
        for i in range(self.num_layers):
            # Multi-head attention
            attn_output = self.attention_blocks[i](x, x, training=training)
            x = self.layer_norms[i*2](x + attn_output)
            
            # MLP
            mlp_output = self.mlp_blocks[i](x, training=training)
            x = self.layer_norms[i*2 + 1](x + mlp_output)
        
        # Global average pooling
        return self.global_pool(x)

class AttentionFusion(tf.keras.layers.Layer):
    def __init__(self, feature_dim=512, **kwargs):
        super().__init__(**kwargs)
        self.feature_dim = feature_dim
        
        self.cnn_gate = tf.keras.layers.Dense(1, activation='sigmoid')
        self.vit_gate = tf.keras.layers.Dense(1, activation='sigmoid')
        self.fusion_layer = tf.keras.layers.Dense(feature_dim, activation='relu')
        self.dropout = tf.keras.layers.Dropout(0.3)
        
    def call(self, cnn_features, vit_features, training=None):
        # Attention gating
        cnn_weight = self.cnn_gate(cnn_features)
        vit_weight = self.vit_gate(vit_features)
        
        # Normalize weights
        total = cnn_weight + vit_weight + 1e-8
        cnn_weight = cnn_weight / total
        vit_weight = vit_weight / total
        
        # Weighted fusion
        fused = tf.concat([
            cnn_features * cnn_weight,
            vit_features * vit_weight
        ], axis=1)
        
        fused = self.fusion_layer(fused)
        fused = self.dropout(fused, training=training)
        
        return fused

class HybridCNNViT(tf.keras.Model):
    def __init__(self, config, num_classes=2, **kwargs):
        super().__init__(**kwargs)
        self.config = config
        self.num_classes = num_classes
        
        # Feature extractors
        self.cnn_extractor = SimpleCNNExtractor(config.CNN_FEATURE_DIM)
        self.vit_extractor = SimpleViTExtractor(
            embed_dim=config.CNN_FEATURE_DIM,  # Match CNN feature dim
            num_heads=8,
            num_layers=4
        )
        
        # Fusion
        self.fusion = AttentionFusion(config.CNN_FEATURE_DIM)
        
        # Classifier
        self.classifier = tf.keras.Sequential([
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(num_classes, activation='softmax')
        ])
        
    def call(self, inputs, training=None):
        # Extract features
        cnn_features = self.cnn_extractor(inputs, training=training)
        vit_features = self.vit_extractor(inputs, training=training)
        
        # Fuse features
        fused_features = self.fusion(cnn_features, vit_features, training=training)
        
        # Classify
        output = self.classifier(fused_features, training=training)
        
        return output
    
    def build_model(self):
        """Build the model"""
        print("Building hybrid CNN-ViT model...")
        
        # Build by calling with dummy input
        dummy_input = tf.random.normal((1, 224, 224, 3))
        _ = self(dummy_input, training=False)
        
        print("Model built successfully!")
        print(f"Total parameters: {self.count_params():,}")
        
        return self

# Simple test function
def test_model():
    """Test the model creation"""
    class MockConfig:
        CNN_FEATURE_DIM = 512
    
    config = MockConfig()
    
    try:
        model = HybridCNNViT(config)
        model.build_model()
        
        # Test forward pass
        test_input = tf.random.normal((2, 224, 224, 3))
        output = model(test_input, training=False)
        print(f"Test output shape: {output.shape}")
        print("Model test successful!")
        return True
        
    except Exception as e:
        print(f"Model test failed: {e}")
        return False

if __name__ == "__main__":
    test_model()