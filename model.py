import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input, BatchNormalization
from tensorflow.keras import mixed_precision

# Keep Mixed Precision for speed
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)

def build_cnn(input_shape, num_classes):
    model = Sequential([
        Input(shape=input_shape),
        
        # Block 1
        Conv2D(64, (3, 2), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3, 2), activation='relu', padding='same'),
        MaxPooling2D((2, 1)),
        
        # Block 2
        Conv2D(128, (3, 1), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3, 1), activation='relu', padding='same'),
        MaxPooling2D((2, 1)),
        
        # Classifier
        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        # Float32 output is required for numeric stability in Softmax
        Dense(num_classes, activation='softmax', dtype='float32')
    ])

    # Slightly lower learning rate for the deeper model
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model