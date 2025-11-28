import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path

# Caminho para o dataset dividido
BASE_DIR = Path(r"D:\download\screw\screw\dataset")

train_dir = BASE_DIR / "train"
val_dir = BASE_DIR / "val"
test_dir = BASE_DIR / "test"

# Parâmetros
img_height = 224
img_width = 224
batch_size = 32

# ----------------------------
# 1) Carregar conjuntos
# ----------------------------
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    train_dir,
    label_mode="int",
    shuffle=True,
    seed=42,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    val_dir,
    label_mode="int",
    shuffle=True,
    seed=42,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    test_dir,
    label_mode="int",
    shuffle=False,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("Classes detectadas:", class_names)
print("Número de classes:", num_classes)
# Deve imprimir: ["defect", "good"] ou ["good", "defect"]

# ----------------------------
# 2) Otimização do dataset
# ----------------------------
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().shuffle(500).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)
test_ds = test_ds.cache().prefetch(AUTOTUNE)

# ----------------------------
# 3) Modelo CNN simples
# ----------------------------
model = models.Sequential([
    layers.Input(shape=(img_height, img_width, 3)),
    layers.Rescaling(1./255),

    layers.Conv2D(32, (3,3), activation="relu"),
    layers.MaxPool2D(),

    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPool2D(),

    layers.Conv2D(128, (3,3), activation="relu"),
    layers.MaxPool2D(),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),

    # 2 classes → saída com softmax
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ----------------------------
# 4) Treinamento
# ----------------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=12
)

# ----------------------------
# 5) Avaliação
# ----------------------------
test_loss, test_acc = model.evaluate(test_ds)
print(f"\n📊 Acurácia final no TESTE: {test_acc:.4f}")

# ----------------------------
# 6) Salvar o modelo
# ----------------------------
model.save("screw_cnn_binary.keras")
print("\n💾 Modelo salvo como screw_cnn_binary.keras")
