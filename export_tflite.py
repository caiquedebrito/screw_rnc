import tensorflow as tf
import os

# Caminho do seu modelo treinado
MODEL_PATH = "screw_cnn_binary.keras"

# ----------------------------
# 1) Carregar o modelo Keras
# ----------------------------
print("📥 Carregando modelo Keras...")

model = tf.keras.models.load_model(MODEL_PATH)

# ----------------------------
# 2) Conversão padrão para TFLite
# ----------------------------
print("🔄 Convertendo para TFLite...")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Salvar modelo padrão
tflite_path = "screw_model.tflite"
with open(tflite_path, "wb") as f:
    f.write(tflite_model)

print(f"💾 Modelo TFLite salvo em: {tflite_path}")

# ----------------------------
# 3) Criar versão OTIMIZADA (recomendado para Labrador)
# ----------------------------
print("⚡ Otimizando modelo para dispositivo embarcado...")

converter_opt = tf.lite.TFLiteConverter.from_keras_model(model)
converter_opt.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_opt_model = converter_opt.convert()

tflite_opt_path = "screw_model_optimized.tflite"
with open(tflite_opt_path, "wb") as f:
    f.write(tflite_opt_model)

print(f"💾 Modelo otimizado salvo em: {tflite_opt_path}")

# ----------------------------
# 4) Exibir tamanhos dos arquivos
# ----------------------------
size_keras = os.path.getsize(MODEL_PATH) / 1024 / 1024
size_tflite = os.path.getsize(tflite_path) / 1024 / 1024
size_tflite_opt = os.path.getsize(tflite_opt_path) / 1024 / 1024

print("\n📊 TAMANHOS DOS MODELOS:")
print(f"• Modelo Keras: {size_keras:.2f} MB")
print(f"• TFLite normal: {size_tflite:.2f} MB")
print(f"• TFLite otimizado: {size_tflite_opt:.2f} MB  (ideal para Labrador!)")
