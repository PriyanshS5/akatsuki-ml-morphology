# 4_train_classifier.py
import pathlib
from tensorflow.keras.preprocessing import image_dataset_from_directory

DATA_DIR = pathlib.Path("dataset_clusters")
BATCH = 16
IMG_SIZE = (224,224)
SEED = 42

train_ds = image_dataset_from_directory(DATA_DIR,
                                        validation_split=0.2,
                                        subset="training",
                                        seed=SEED,
                                        image_size=IMG_SIZE,
                                        batch_size=BATCH)
val_ds = image_dataset_from_directory(DATA_DIR,
                                      validation_split=0.2,
                                      subset="validation",
                                      seed=SEED,
                                      image_size=IMG_SIZE,
                                      batch_size=BATCH)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)

# Prefetch for performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# Build model
base = MobileNetV2(weights='imagenet', include_top=False, pooling='avg', input_shape=(224,224,3))
base.trainable = False

inputs = tf.keras.Input(shape=(224,224,3))
x = preprocess_input(inputs)
x = base(x, training=False)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)
model = models.Model(inputs, outputs)

model.compile(optimizer=optimizers.Adam(1e-4),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.summary()

# Train
EPOCHS = 12
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

# Optionally unfreeze last block and fine-tune (if you have enough data)
base.trainable = True
# freeze first N layers if desired
for layer in base.layers[:-20]:
    layer.trainable = False
model.compile(optimizer=optimizers.Adam(1e-5),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
fine_epochs = 6
history_f = model.fit(train_ds, validation_data=val_ds, epochs=fine_epochs)
