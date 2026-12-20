"""Module 2: Disease Detection (Deep Learning). Google Colab GPU वर चालवणे चांगले."""
import json
import os
import tensorflow as tf
from tensorflow.keras import layers

#`data/PlantVillage/<Disease_Name>/photo.jpg`
DATA, SIZE, BATCH = "data/PlantVillage", (224, 224), 32

def load(subset):
    return tf.keras.utils.image_dataset_from_directory(
        DATA, validation_split=0.2, subset=subset, seed=42,
        image_size=SIZE, batch_size=BATCH)

train, val = load("training"), load("validation")
classes = train.class_names

base = tf.keras.applications.MobileNetV2(
    input_shape=SIZE + (3,), include_top=False, weights="imagenet")
base.trainable = False  # Transfer learning

inputs = tf.keras.Input(shape=SIZE + (3,))
x = layers.RandomFlip("horizontal")(inputs)
x = layers.RandomRotation(0.1)(x)
x = layers.Rescaling(1 / 127.5, offset=-1)(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(len(classes), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=5)

os.makedirs("models", exist_ok=True)
model.save("models/disease.keras")
with open("models/classes.json", "w") as f:
    json.dump(classes, f)
