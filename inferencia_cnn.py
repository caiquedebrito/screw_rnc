import numpy as np
from PIL import Image
from tflite_runtime.interpreter import Interpreter

MODEL_PATH = "screw_model_optimized.tflite"
IMG_SIZE = (224, 224)

# --------------------
# 1) Carregar modelo TFLite
# --------------------
print("📥 Carregando modelo TFLite na Labrador...")

interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# --------------------
# 2) Pré-processar imagem
# --------------------
def load_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize(IMG_SIZE)
    img = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(img, axis=0)

# --------------------
# 3) Função de inferência
# --------------------
def predict(img_path):
    img = load_image(img_path)
    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])
    pred = np.argmax(output)
    confidence = output[0][pred]

    classes = ["defect", "good"]
    return classes[pred], confidence

# --------------------
# 4) Teste rápido
# --------------------
if __name__ == "__main__":
    img_paths = ['000.png', '001.png', '006.png', '007.png']
    for img_path in img_paths:
        cls, conf = predict(img_path)
        print("\n🔍 Resultado na Labrador:")
        print("Classe:", cls)
        print("Confiança:", conf)
