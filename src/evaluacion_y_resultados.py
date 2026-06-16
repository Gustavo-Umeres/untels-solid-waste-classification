import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score

# --- 1. CONFIGURACIÓN ---
MODEL_PATH = "modelo_residuos_12_clases.keras"
MODEL_F2_PATH = "model_checkpoint_f2.keras"
MODEL_F1_PATH = "model_checkpoint_f1.keras"
DATASET_PATH = "dataset_split/test"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

print("Cargando modelo EfficientNetV2B3...")
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Modelo final cargado desde '{MODEL_PATH}'")
elif os.path.exists(MODEL_F2_PATH):
    model = tf.keras.models.load_model(MODEL_F2_PATH)
    print(f"Modelo final no encontrado. Cargando checkpoint intermedio de Fase 2: '{MODEL_F2_PATH}'")
elif os.path.exists(MODEL_F1_PATH):
    model = tf.keras.models.load_model(MODEL_F1_PATH)
    print(f"Modelo final no encontrado. Cargando checkpoint de Fase 1: '{MODEL_F1_PATH}'")
else:
    raise FileNotFoundError("No se encontró ningún modelo o checkpoint para evaluar.")

# --- 2. PREPARACIÓN DE DATOS ---
print("\nPreparando datos de prueba...")
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
test_data = test_datagen.flow_from_directory(
    DATASET_PATH, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', shuffle=False 
)

class_labels = list(test_data.class_indices.keys())

# --- 3. EJECUCIÓN DE PREDICCIONES CNN ---
print(f"\nRealizando inferencias en el set de prueba ({len(class_labels)} clases)...")
y_pred_probs = model.predict(test_data)
y_pred_cnn = np.argmax(y_pred_probs, axis=1)
y_true = test_data.classes

# --- 4. GENERACIÓN DE FIGURAS BÁSICAS ---
# Matriz de Confusión CNN
plt.figure(figsize=(10, 8))
cm_cnn = confusion_matrix(y_true, y_pred_cnn)
sns.heatmap(cm_cnn, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_labels, yticklabels=class_labels)
plt.title('Matriz de Confusión - EfficientNetV2B3 (12 Clases)')
plt.ylabel('Etiqueta Verdadera')
plt.xlabel('Etiqueta Predicha')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('cnn_matrix_sota.png')
plt.close()

# --- 5. CÁLCULO DE MÉTRICAS FINALES (TABLAS) ---
loss, accuracy = model.evaluate(test_data, verbose=0)
precision = precision_score(y_true, y_pred_cnn, average='weighted')
recall = recall_score(y_true, y_pred_cnn, average='weighted')
f1 = f1_score(y_true, y_pred_cnn, average='weighted')

# Calcular especificidad por clase
cm_cnn = confusion_matrix(y_true, y_pred_cnn)
total = len(y_true)
class_specificities = []
for i in range(len(class_labels)):
    tp = cm_cnn[i, i]
    fp = np.sum(cm_cnn[:, i]) - tp
    fn = np.sum(cm_cnn[i, :]) - tp
    tn = total - tp - fp - fn
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    class_specificities.append(spec)

macro_specificity = np.mean(class_specificities)
weighted_specificity = np.average(class_specificities, weights=np.bincount(y_true))

print("\n" + "="*40)
print("MÉTRICAS FINALES (PARA TABLA DE RESULTADOS)")
print("="*40)
print(f"Accuracy:            {accuracy:.4f}")
print(f"Precision (Sens.):   {precision:.4f}")
print(f"Recall:              {recall:.4f}")
print(f"F1-Score:            {f1:.4f}")
print(f"Especificidad Macro: {macro_specificity:.4f}")
print(f"Especificidad Pond:  {weighted_specificity:.4f}")

reporte = classification_report(y_true, y_pred_cnn, target_names=class_labels)
print("\nREPORTE DETALLADO:")
print(reporte)

# --- 6. GUARDAR RESULTADOS PARA POST-PROCESAMIENTO ---
print("\nGuardando resultados crudos y reporte...")
with open("reporte_metricas_final_sota.txt", "w") as f:
    f.write("=== MÉTRICAS FINALES (SOTA 12 CLASES) ===\n")
    f.write(f"Accuracy:            {accuracy:.4f}\n")
    f.write(f"Precision:           {precision:.4f}\n")
    f.write(f"Recall:              {recall:.4f}\n")
    f.write(f"F1-Score:            {f1:.4f}\n")
    f.write(f"Especificidad Macro: {macro_specificity:.4f}\n")
    f.write(f"Especificidad Pond:  {weighted_specificity:.4f}\n\n")
    f.write("=== ESPECIFICIDAD DETALLADA POR CLASE ===\n")
    for idx, label in enumerate(class_labels):
        f.write(f" - {label:15s}: {class_specificities[idx]:.4f}\n")
    f.write("\n=== REPORTE DETALLADO ===\n")
    f.write(reporte)

np.savez("resultados_evaluacion_sota.npz", 
         y_true=y_true, 
         y_pred_cnn=y_pred_cnn, 
         y_pred_probs=y_pred_probs, 
         class_labels=class_labels)

print("Datos guardados en 'resultados_evaluacion_sota.npz'.")
print("Puedes ejecutar 'graficos_investigacion.py' para generar las figuras estadísticas de alta resolución.")

# --- 7. VISUALIZACIÓN BÁSICA DE EJEMPLOS ---
def plot_samples(test_data, y_pred, labels):
    plt.figure(figsize=(15, 10))
    images, _ = next(test_data)
    for i in range(min(12, len(images))):
        plt.subplot(3, 4, i + 1)
        plt.imshow(images[i])
        color = 'green' if y_pred[i] == test_data.classes[i] else 'red'
        plt.title(f"Pred: {labels[y_pred[i]]}", color=color, fontsize=10)
        plt.axis('off')
    plt.tight_layout()
    plt.savefig('ejemplos_predicciones_sota.png')
    plt.close()

plot_samples(test_data, y_pred_cnn, class_labels)

# --- 8. EVALUACIÓN OPCIONAL DEL DATASET EXTERNO (TRASHNET - 6 CLASES) ---
EXTERNAL_PATH = "dataset_externo"
external_found = False
for root, dirs, files in os.walk(EXTERNAL_PATH):
    if "paper" in dirs and "plastic" in dirs and "metal" in dirs:
        EXTERNAL_PATH = root
        external_found = True
        break

if external_found:
    print("\n" + "="*40)
    print("EVALUACIÓN DEL DATASET EXTERNO (TRASHNET - 6 CLASES)")
    print("="*40)
    ext_data = test_datagen.flow_from_directory(
        EXTERNAL_PATH, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='categorical', shuffle=False
    )
    if len(ext_data) > 0:
        ext_probs = model.predict(ext_data)
        ext_pred_indices = np.argmax(ext_probs, axis=1)
        ext_true_indices = ext_data.classes
        total_ext = len(ext_true_indices)
        
        ext_class_labels = list(ext_data.class_indices.keys()) # ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
        
        y_ext_true_mapped = []
        y_ext_pred_mapped = []
        correct = 0
        
        glass_subclasses = {'brown-glass', 'green-glass', 'white-glass'}
        
        for idx in range(total_ext):
            true_label_name = ext_class_labels[ext_true_indices[idx]]
            pred_label_name = class_labels[ext_pred_indices[idx]]
            
            # Mapeo y normalización
            if pred_label_name in glass_subclasses:
                normalized_pred = 'glass'
            elif pred_label_name in ext_class_labels:
                normalized_pred = pred_label_name
            else:
                # battery, biological, clothes, shoes
                normalized_pred = 'other'
                
            y_ext_true_mapped.append(true_label_name)
            y_ext_pred_mapped.append(normalized_pred)
            
            if true_label_name == normalized_pred:
                correct += 1
                
        ext_acc = correct / total_ext
        print(f"\n>>> Accuracy en el Dataset Externo (TrashNet): {ext_acc*100:.2f}%")
        
        # Matriz de Confusión Externa Mapeada
        plt.figure(figsize=(10, 8))
        cm_labels = ext_class_labels + ['other']
        cm_ext = confusion_matrix(y_ext_true_mapped, y_ext_pred_mapped, labels=cm_labels)
        sns.heatmap(cm_ext, annot=True, fmt='d', cmap='Oranges',
                    xticklabels=cm_labels, yticklabels=ext_class_labels)
        plt.title('Matriz de Confusión - Dataset Externo TrashNet (6 Clases)')
        plt.ylabel('Etiqueta Verdadera')
        plt.xlabel('Etiqueta Predicha')
        plt.tight_layout()
        plt.savefig('external_matrix_sota.png')
        plt.close()
        print("Matriz de confusión del dataset externo guardada como 'external_matrix_sota.png'")
        
        # Reporte de métricas
        ext_report = classification_report(y_ext_true_mapped, y_ext_pred_mapped, labels=ext_class_labels, zero_division=0)
        print("\nREPORTE DETALLADO DATASET EXTERNO:")
        print(ext_report)
        
        # Guardar en reporte_metricas_final_sota.txt
        with open("reporte_metricas_final_sota.txt", "a") as f:
            f.write("\n\n=== EVALUACIÓN DATASET EXTERNO (TRASHNET - 6 CLASES) ===\n")
            f.write(f"Accuracy en Campo: {ext_acc:.4f}\n\n")
            f.write("=== REPORTE DETALLADO EXTERNO ===\n")
            f.write(ext_report)
    else:
        print("La carpeta 'dataset_externo' está vacía.")
else:
    print("\n" + "="*40)
    print("INFORMACIÓN SOBRE EL DATASET EXTERNO")
    print("="*40)
    print("Aviso: No se detectó la carpeta 'dataset_externo/'.")
    print("Para evaluar, coloca el dataset TrashNet o cualquier otro compatible en 'dataset_externo/'.")

print("\n[PROCESO COMPLETADO]")