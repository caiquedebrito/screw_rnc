import os
import shutil
import random
from pathlib import Path

# Caminho base do dataset MVTec AD
BASE_DIR = Path(r"D:\download\screw\screw")  # <-- TROQUE AQUI

TRAIN_GOOD = BASE_DIR / "train" / "good"
TEST_DIR = BASE_DIR / "test"

# Saída final organizada
OUT_DIR = BASE_DIR / "dataset"

# Remover dataset antigo
if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)

TRAIN_OUT = OUT_DIR / "train"
VAL_OUT = OUT_DIR / "val"
TEST_OUT = OUT_DIR / "test"

# Criar pastas
for folder in [TRAIN_OUT, VAL_OUT, TEST_OUT]:
    (folder / "good").mkdir(parents=True, exist_ok=True)
    (folder / "defect").mkdir(parents=True, exist_ok=True)

print("📁 Pastas criadas!")


# --- 1) Copiar GOOD do treino original ---
print("📥 Copiando imagens GOOD...")

for img in os.listdir(TRAIN_GOOD):
    shutil.copy(TRAIN_GOOD / img, TRAIN_OUT / "good")

print("✔️ GOOD copiado para train/good\n")


# --- 2) Coletar e RENOMEAR imagens de defeito ---
print("🔍 Coletando e renomeando imagens de DEFEITO...")

defect_paths = []

for subfolder in os.listdir(TEST_DIR):
    if subfolder == "good":
        continue  # GOOD é tratado separadamente

    defect_folder = TEST_DIR / subfolder

    for img in os.listdir(defect_folder):

        old_path = defect_folder / img

        # novo nome seguro e único
        new_name = f"{subfolder}_{img}"
        defect_paths.append((old_path, new_name))

print(f"✔️ {len(defect_paths)} imagens de defeito encontradas\n")


# --- 3) Embaralhar e dividir (80/20) ---
random.shuffle(defect_paths)

split_idx = int(len(defect_paths) * 0.8)
train_defects = defect_paths[:split_idx]
val_defects = defect_paths[split_idx:]

print(f"📊 Train defects: {len(train_defects)}")
print(f"📊 Val defects:   {len(val_defects)}\n")


# --- 4) Copiar defeitos renomeados ---
print("📥 Copiando defeitos para train/defect...")

for src, newname in train_defects:
    shutil.copy(src, TRAIN_OUT / "defect" / newname)

print("📥 Copiando defeitos para val/defect...")

for src, newname in val_defects:
    shutil.copy(src, VAL_OUT / "defect" / newname)


# --- 5) Copiar GOOD do TEST ---
print("\n📥 Copiando GOOD do TEST para test/good...")

TEST_GOOD = TEST_DIR / "good"

for img in os.listdir(TEST_GOOD):
    shutil.copy(TEST_GOOD / img, TEST_OUT / "good")


# --- 6) Defeitos restantes no TEST ---
print("📥 Copiando defeitos restantes para test/defect...")

used = set([str(src) for src, _ in train_defects + val_defects])

for subfolder in os.listdir(TEST_DIR):
    if subfolder == "good":
        continue

    defect_folder = TEST_DIR / subfolder

    for img in os.listdir(defect_folder):
        src = defect_folder / img
        if str(src) not in used:
            newname = f"{subfolder}_{img}"
            shutil.copy(src, TEST_OUT / "defect" / newname)

print("\n🎉 Dataset final gerado com sucesso!")
