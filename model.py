import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

# Sample AI plan pricing dataset (simplified for demonstration purposes)
# Features: [num_parameters_billions, dataset_size_tb, cloud_gpus]
dataset = {
    'features': [
        [1, 0.5, 1],  # Small model
        [6, 2, 4],    # Mid-range model
        [20, 10, 16], # Large-scale model
    ],
    'labels': [0, 1, 2]  # Labels: 0 = Basic, 1 = Standard, 2 = Enterprise
}

# Build a simple classifier
model = Sequential([
    Dense(8, activation='relu', input_shape=(3,)),
    Dense(8, activation='relu'),
    Dense(3, activation='softmax')  # Output layer for 3 classes
])

model.compile(optimizer='adam', 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

# Prepare the dataset
features = tf.convert_to_tensor(dataset['features'], dtype=tf.float32)
labels = tf.convert_to_tensor(dataset['labels'], dtype=tf.int32)

# Train the model
model.fit(features, labels, epochs=50, verbose=1)
# The trained model can now predict pricing tiers for new AI plan configurations.

model.summary()