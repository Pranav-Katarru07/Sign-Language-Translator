import tensorflow as tf
from keras import layers, models
from keras.src.legacy.preprocessing.image import ImageDataGenerator


# Optional other packages you might need
import numpy as np
import os


# 2️⃣ Point to your dataset folder
train_dir = "asl_dataset"  # change this if your folder name is different

# 3️⃣ Define image size and batch size
img_size = (64, 64)
batch_size = 64

# 4️⃣ Prepare the data (load and augment images)
datagen = ImageDataGenerator(
    rescale=1./255,            # make pixel values 0–1 instead of 0–255
    validation_split=0.2,      # 20% data for validation (testing)
    rotation_range=15,         # randomly rotate images a bit
    zoom_range=0.1,            # randomly zoom in/out
    horizontal_flip=True       # randomly flip left/right
)

train_data = datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    subset='training'
)

val_data = datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    subset='validation'
)

# 5️⃣ Build your CNN model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(*img_size,3)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(train_data.num_classes, activation='softmax')
])

# 6️⃣ Compile the model (set how it learns)
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 7️⃣ Train (teach) the model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10    # the number of times the model sees all images
)

# 8️⃣ Save the trained model
model.save("asl_cnn_model.h5")
print("✅ Model training complete and saved as asl_cnn_model.h5")