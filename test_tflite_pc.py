import tensorflow as tf
import numpy as np
from PIL import Image
import sys

# Caminho para seu modelo TFLite
MODEL_PATH = "screw_model_optimized.tflite"

# Caminho da imagem a testar
IMAGE_PATH = "dataset/test/defect/scratch_head_022.png"  # <-- coloque a imagem aqui

IMG_SIZE = (224, 224)

# --------------------
# 1) Carregar o modelo
# --------------------
print("📥 Carregando modelo TFLite:", MODEL_PATH)

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# --------------------
# 2) Pré-processar imagem
# --------------------
def load_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize(IMG_SIZE)
    img = np.array(img, dtype=np.float32) / 255.0   # normalização
    img = np.expand_dims(img, axis=0)               # (1, 224, 224, 3)
    return img

img = load_image(IMAGE_PATH)

# --------------------
# 3) Realizar inferência
# --------------------
interpreter.set_tensor(input_details[0]["index"], img)
interpreter.invoke()

output = interpreter.get_tensor(output_details[0]["index"])
pred = np.argmax(output)

# --------------------
# 4) Interpretar resultado
# --------------------
classes = ["defect", "good"]   # ORDEM DEVE SER A MESMA DO DATASET

print("\n🔍 Resultado da inferência:")
print("Classe predita:", classes[pred])
print("Confiança:", output[0][pred])
