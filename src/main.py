import os
import shutil
import json
import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import splitfolders
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetV2B3
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

# --- SETUP RANDOM SEED FOR SCIENTIFIC REPRODUCIBILITY ---
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

# --- CONFIGURACIÓN DE RENDIMIENTO (CPU Y GPU) ---
# 1. Configuración de Hilos de CPU (Intel Core Ultra 9)
print("Configurando TensorFlow para procesador multi-núcleo...")
tf.config.threading.set_intra_op_parallelism_threads(16)
tf.config.threading.set_inter_op_parallelism_threads(4)

# 2. Configuración de GPU NVIDIA (Crecimiento de Memoria VRAM)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"¡GPU NVIDIA detectada y configurada con crecimiento de memoria!: {gpus}")
    except RuntimeError as e:
        print(f"Advertencia al configurar la GPU: {e}")
else:
    print("No se detectó GPU activa en TensorFlow. Corriendo en modo CPU.")


# --- 1. CONFIGURACIÓN DE KAGGLE Y DESCARGA DEL DATASET ---
def setup_kaggle_and_download():
    print("Configurando credenciales de Kaggle...")
    user_home = os.path.expanduser("~")
    kaggle_path = os.path.join(user_home, ".kaggle")
    
    if not os.path.exists(kaggle_path):
        os.makedirs(kaggle_path)
    
    if os.path.exists("kaggle.json"):
        shutil.copy("kaggle.json", os.path.join(kaggle_path, "kaggle.json"))
    else:
        print("Aviso: No se encontró 'kaggle.json'. Asegúrate de que esté configurado en ~/.kaggle para poder descargar.")

    dataset_dir = "garbage_classification_dataset"
    if not os.path.exists(dataset_dir):
        print("Descargando el dataset de 12 clases SOTA (mostafaabla/garbage-classification)...")
        import kaggle
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files('mostafaabla/garbage-classification', path=dataset_dir, unzip=True)
    else:
        print("Dataset ya descargado y extraído.")
        
    return dataset_dir

# --- 2. PROCESAMIENTO DE DATOS ---
BASE_DIR = setup_kaggle_and_download()
# Búsqueda dinámica del directorio de imágenes para evitar fallos si se extrae con subcarpetas
for root, dirs, files in os.walk(BASE_DIR):
    if "paper" in dirs and "plastic" in dirs and "metal" in dirs:
        BASE_DIR = root
        break

print(f"Directorio base del dataset: {BASE_DIR}")

if not os.path.exists("dataset_split"):
    print("Dividiendo el dataset en Train (70%), Val (20%), Test (10%)...")
    splitfolders.ratio(BASE_DIR, output="dataset_split", seed=42, ratio=(0.7, 0.2, 0.1))

# --- 3. GENERADORES Y BALANCEO ---
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

print("\nPreparando Generadores de Datos (con Aumento Avanzado)...")
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_data = train_datagen.flow_from_directory("dataset_split/train", target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical')
val_data = val_test_datagen.flow_from_directory("dataset_split/val", target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical')
test_data = val_test_datagen.flow_from_directory("dataset_split/test", target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False)

print("\nCalculando pesos de clases para contrarrestar el desbalanceo...")
class_indices = train_data.class_indices
labels = train_data.classes
classes = np.unique(labels)
class_weights_array = compute_class_weight(class_weight='balanced', classes=classes, y=labels)
class_weights_dict = dict(zip(classes, class_weights_array))

print("Pesos asignados a cada clase:")
for cls, idx in class_indices.items():
    print(f" - {cls}: {class_weights_dict[idx]:.2f}")


# --- 4. CALLBACK DE CHECKPOINT PERSONALIZADO ---
class SaveCheckpointCallback(tf.keras.callbacks.Callback):
    def __init__(self, phase, state_path, model_path, state_manager):
        super(SaveCheckpointCallback, self).__init__()
        self.phase = phase
        self.state_path = state_path
        self.model_path = model_path
        self.state_manager = state_manager

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        # Guardar historial métrica a métrica en float nativo de Python para que sea serializable en JSON
        hist_key = f"history_f{self.phase}"
        for key, value in logs.items():
            if key not in self.state_manager[hist_key]:
                self.state_manager[hist_key][key] = []
            self.state_manager[hist_key][key].append(float(value))
        
        # Guardar modelo completo (.keras) de forma segura usando un archivo temporal y renombrando
        temp_model_path = self.model_path + ".tmp.keras"
        self.model.save(temp_model_path)
        if os.path.exists(self.model_path):
            try:
                os.remove(self.model_path)
            except Exception as e:
                print(f"\n[Aviso] No se pudo borrar el checkpoint anterior, se sobrescribirá: {e}")
        try:
            os.rename(temp_model_path, self.model_path)
        except Exception as e:
            print(f"\n[Aviso] No se pudo renombrar el archivo temporal de modelo. Guardando directo: {e}")
            self.model.save(self.model_path)
        
        # Guardar estado JSON
        self.state_manager["current_phase"] = self.phase
        self.state_manager["last_epoch"] = epoch + 1
        
        temp_state_path = self.state_path + ".tmp"
        with open(temp_state_path, "w") as f:
            json.dump(self.state_manager, f, indent=4)
        if os.path.exists(self.state_path):
            try:
                os.remove(self.state_path)
            except Exception as e:
                pass
        try:
            os.rename(temp_state_path, self.state_path)
        except Exception as e:
            with open(self.state_path, "w") as f:
                json.dump(self.state_manager, f, indent=4)
        
        print(f"\n>>> [Fase {self.phase}] Progreso guardado: época {epoch + 1} completada.")


# --- 5. ADMINISTRADOR DE ESTADO DE ENTRENAMIENTO ---
STATE_FILE = "checkpoint_state.json"
MODEL_F1_PATH = "model_checkpoint_f1.keras"
MODEL_F2_PATH = "model_checkpoint_f2.keras"
FINAL_MODEL_PATH = "modelo_residuos_12_clases.keras"

EPOCHS_F1 = 10
EPOCHS_F2 = 25

if os.path.exists(STATE_FILE):
    print(f"\nCargando estado de entrenamiento existente desde '{STATE_FILE}'...")
    try:
        with open(STATE_FILE, "r") as f:
            state_manager = json.load(f)
    except Exception as e:
        print(f"Error al cargar '{STATE_FILE}': {e}. Iniciando nuevo entrenamiento...")
        state_manager = {
            "current_phase": 1,
            "last_epoch": 0,
            "history_f1": {},
            "history_f2": {}
        }
else:
    print("\nNo se encontró estado previo. Iniciando nuevo entrenamiento...")
    state_manager = {
        "current_phase": 1,
        "last_epoch": 0,
        "history_f1": {},
        "history_f2": {}
    }

# Callbacks base para Early Stopping y Reduce LR
early_stop_f1 = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
reduce_lr_f1 = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=0.00001)

early_stop_f2 = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr_f2 = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)

# --- FASE 1: Feature Extraction (Base Congelada) ---
if state_manager["current_phase"] == 1:
    initial_epoch = state_manager["last_epoch"]
    if initial_epoch > 0 and os.path.exists(MODEL_F1_PATH):
        print(f"\n>>> Reanudando FASE 1 desde la época {initial_epoch}...")
        model = tf.keras.models.load_model(MODEL_F1_PATH)
    else:
        print("\n--- INICIANDO FASE 1: Feature Extraction ---")
        print("Construyendo modelo EfficientNetV2B3...")
        base_model = EfficientNetV2B3(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
        base_model.trainable = False  # Congelar fase 1

        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='swish'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(len(class_indices), activation='softmax')
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        initial_epoch = 0

    if initial_epoch < EPOCHS_F1:
        checkpoint_cb = SaveCheckpointCallback(phase=1, state_path=STATE_FILE, model_path=MODEL_F1_PATH, state_manager=state_manager)
        model.fit(
            train_data, 
            validation_data=val_data, 
            epochs=EPOCHS_F1, 
            initial_epoch=initial_epoch,
            class_weight=class_weights_dict,
            callbacks=[early_stop_f1, reduce_lr_f1, checkpoint_cb],
            workers=4,               # Reducido a 4 para mitigar la congestión del GIL en Windows
            use_multiprocessing=False, # Seguro para Windows
            verbose=2                # Imprime una línea por época, eliminando la latencia de impresión por lote
        )
    
    # Transición a la Fase 2
    print("\n--- Transicionando a la FASE 2: Fine-Tuning ---")
    state_manager["current_phase"] = 2
    state_manager["last_epoch"] = 0
    
    # Descongelar el modelo para Fine-Tuning
    base_model = model.layers[0]
    base_model.trainable = True
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Guardar modelo inicial de Fase 2
    model.save(MODEL_F2_PATH)
    with open(STATE_FILE, "w") as f:
        json.dump(state_manager, f, indent=4)

# --- FASE 2: Fine-Tuning (Base Descongelada) ---
if state_manager["current_phase"] == 2:
    initial_epoch = state_manager["last_epoch"]
    print(f"\n--- INICIANDO FASE 2: Fine-Tuning de la red completa (Época inicial: {initial_epoch}) ---")
    if os.path.exists(MODEL_F2_PATH):
        print("Cargando checkpoint de la Fase 2...")
        model = tf.keras.models.load_model(MODEL_F2_PATH)
    else:
        # En caso de que no existiera el archivo de la fase 2 por algún motivo
        print("Construyendo modelo para Fase 2 desde el último de la Fase 1...")
        if os.path.exists(MODEL_F1_PATH):
            model = tf.keras.models.load_model(MODEL_F1_PATH)
        else:
            raise FileNotFoundError("No se encontró ningún checkpoint de la Fase 1 o Fase 2.")
        base_model = model.layers[0]
        base_model.trainable = True
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        model.save(MODEL_F2_PATH)

    if initial_epoch < EPOCHS_F2:
        checkpoint_cb = SaveCheckpointCallback(phase=2, state_path=STATE_FILE, model_path=MODEL_F2_PATH, state_manager=state_manager)
        model.fit(
            train_data, 
            validation_data=val_data, 
            epochs=EPOCHS_F2, 
            initial_epoch=initial_epoch,
            class_weight=class_weights_dict,
            callbacks=[early_stop_f2, reduce_lr_f2, checkpoint_cb],
            workers=4,               # Reducido a 4 para mitigar la congestión del GIL en Windows
            use_multiprocessing=False,
            verbose=2                # Imprime una línea por época, eliminando la latencia de impresión por lote
        )

    print("\n--- ENTRENAMIENTO FINALIZADO EXITOSAMENTE ---")
    state_manager["current_phase"] = "finished"
    with open(STATE_FILE, "w") as f:
        json.dump(state_manager, f, indent=4)

# Cargar el modelo final entrenado para evaluación final
if state_manager["current_phase"] == "finished":
    print("\nProcesando resultados finales...")
    if os.path.exists(MODEL_F2_PATH):
        model = tf.keras.models.load_model(MODEL_F2_PATH)
    elif os.path.exists(FINAL_MODEL_PATH):
        model = tf.keras.models.load_model(FINAL_MODEL_PATH)
    else:
        raise FileNotFoundError("No se encontró ningún modelo entrenado para la evaluación final.")

# --- 6. GUARDADO Y GRÁFICOS DE ENTRENAMIENTO ---
if not os.path.exists(FINAL_MODEL_PATH) and os.path.exists(MODEL_F2_PATH):
    shutil.copy(MODEL_F2_PATH, FINAL_MODEL_PATH)
    print(f"\nModelo final guardado en '{FINAL_MODEL_PATH}'")

print("\nEvaluando rendimiento del modelo en el set de prueba...")
loss, acc = model.evaluate(test_data)
print(f"\n>>> Accuracy final en Test: {acc*100:.2f}%")

# Combinar historiales para graficar el proceso completo
history_acc = state_manager["history_f1"].get('accuracy', []) + state_manager["history_f2"].get('accuracy', [])
history_val_acc = state_manager["history_f1"].get('val_accuracy', []) + state_manager["history_f2"].get('val_accuracy', [])
history_loss = state_manager["history_f1"].get('loss', []) + state_manager["history_f2"].get('loss', [])
history_val_loss = state_manager["history_f1"].get('val_loss', []) + state_manager["history_f2"].get('val_loss', [])

if history_loss:
    plt.figure(figsize=(8, 6))
    plt.plot(history_loss, label='Train Loss', color='red')
    plt.plot(history_val_loss, label='Val Loss', color='orange')
    plt.title('Pérdida de Entrenamiento y Validación (EfficientNetV2B3)')
    plt.xlabel('Épocas')
    plt.ylabel('Pérdida')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_loss_sota.png')
    plt.close()

if history_acc:
    plt.figure(figsize=(8, 6))
    plt.plot(history_acc, label='Train Acc', color='blue')
    plt.plot(history_val_acc, label='Val Acc', color='green')
    plt.title(f'Precisión de Entrenamiento y Validación - Final: {acc*100:.2f}%')
    plt.xlabel('Épocas')
    plt.ylabel('Precisión')
    plt.legend()
    plt.grid(True)
    plt.savefig('accuracy_sota.png')
    plt.close()

print("[PROCESO COMPLETADO EXITOSAMENTE]")