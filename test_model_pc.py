import numpy as np
from PIL import Image
import tensorflow as tf
from pathlib import Path

IMG_SIZE = (224, 224)
CLASS_NAMES = [
    "good",
    "manipulated_front",
    "scratch_head",
    "stratch_neck",
    "thread_side",
    "thread_top",
]

def load_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize(IMG_SIZE)
    img = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(img, axis=0)

def predict_tflite_pc(model_path, img_path):
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    img = load_image(img_path)

    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])
    idx = np.argmax(output)

    print("Classe prevista:", CLASS_NAMES[idx])
    print("Probabilidades:", output)

# TESTE
predict_tflite_pc("screw_multiclass.tflite", "test/manipulated_front/011.png")
