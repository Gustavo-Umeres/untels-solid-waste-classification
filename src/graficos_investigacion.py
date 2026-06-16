import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, roc_curve, auc, 
                             precision_recall_curve, average_precision_score,
                             precision_recall_fscore_support)
import os

# Configuración de estilo visual para papers
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})

def load_data(filepath="resultados_evaluacion_sota.npz"):
    if not os.path.exists(filepath):
        print(f"Error: No se encontró el archivo {filepath}.")
        print("Por favor ejecuta primero 'evaluacion_y_resultados.py' para generarlo.")
        return None
    
    data = np.load(filepath)
    return data['y_true'], data['y_pred_cnn'], data['y_pred_probs'], data['class_labels']

def plot_confusion_matrix(y_true, y_pred, class_labels, title="Matriz de Confusión CNN", filename="paper_cm_sota.png"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_labels, yticklabels=class_labels,
                cbar_kws={'label': 'Número de Ejemplos'})
    plt.title(title, pad=15, fontweight='bold')
    plt.ylabel('Etiqueta Verdadera', fontweight='bold')
    plt.xlabel('Etiqueta Predicha', fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"Guardado: {filename}")
    plt.close()

def plot_roc_curves(y_true, y_pred_probs, class_labels, filename="paper_roc_curves_sota.png"):
    plt.figure(figsize=(12, 10))
    
    from sklearn.preprocessing import label_binarize
    y_true_bin = label_binarize(y_true, classes=range(len(class_labels)))
    n_classes = len(class_labels)
    
    cmap = plt.get_cmap('tab20')
    colors = [cmap(i) for i in range(n_classes)]
    
    for i, color in zip(range(n_classes), colors):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f'{class_labels[i]} (AUC = {roc_auc:0.4f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Aleatorio')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Falsos Positivos', fontweight='bold')
    plt.ylabel('Verdaderos Positivos', fontweight='bold')
    plt.title('Curvas ROC Multiclase (12 Clases)', pad=15, fontweight='bold')
    # Mover la leyenda fuera del gráfico
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"Guardado: {filename}")
    plt.close()

def plot_precision_recall_curves(y_true, y_pred_probs, class_labels, filename="paper_pr_curves_sota.png"):
    plt.figure(figsize=(12, 10))
    
    from sklearn.preprocessing import label_binarize
    y_true_bin = label_binarize(y_true, classes=range(len(class_labels)))
    n_classes = len(class_labels)
    
    cmap = plt.get_cmap('tab20')
    colors = [cmap(i) for i in range(n_classes)]
    
    for i, color in zip(range(n_classes), colors):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_pred_probs[:, i])
        ap = average_precision_score(y_true_bin[:, i], y_pred_probs[:, i])
        plt.plot(recall, precision, color=color, lw=2,
                 label=f'{class_labels[i]} (AP = {ap:0.4f})')

    plt.xlabel('Recall (Exhaustividad)', fontweight='bold')
    plt.ylabel('Precision (Precisión)', fontweight='bold')
    plt.title('Curvas Precision-Recall (12 Clases)', pad=15, fontweight='bold')
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"Guardado: {filename}")
    plt.close()

def plot_metrics_bar_chart(y_true, y_pred, class_labels, filename="paper_metrics_bar_sota.png"):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=None)
    
    x = np.arange(len(class_labels))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(16, 8))
    rects1 = ax.bar(x - width, precision, width, label='Precisión', color='#4C72B0')
    rects2 = ax.bar(x, recall, width, label='Recall', color='#55A868')
    rects3 = ax.bar(x + width, f1, width, label='F1-Score', color='#C44E52')
    
    ax.set_ylabel('Puntuación', fontweight='bold')
    ax.set_title('Desempeño de Clasificación por Categoría (12 Clases)', pad=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(class_labels, rotation=45, ha='right', fontweight='bold')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=3)
    
    plt.ylim([0, 1.1])
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"Guardado: {filename}")
    plt.close()

def plot_training_curves(state_filepath="checkpoint_state.json"):
    if not os.path.exists(state_filepath):
        print(f"Aviso: No se encontró '{state_filepath}', no se graficarán las curvas de entrenamiento.")
        return
    
    try:
        import json
        with open(state_filepath, "r") as f:
            state_manager = json.load(f)
            
        history_acc = state_manager["history_f1"].get('accuracy', []) + state_manager["history_f2"].get('accuracy', [])
        history_val_acc = state_manager["history_f1"].get('val_accuracy', []) + state_manager["history_f2"].get('val_accuracy', [])
        history_loss = state_manager["history_f1"].get('loss', []) + state_manager["history_f2"].get('loss', [])
        history_val_loss = state_manager["history_f1"].get('val_loss', []) + state_manager["history_f2"].get('val_loss', [])
        
        if history_loss:
            plt.figure(figsize=(10, 6))
            plt.plot(history_loss, label='Pérdida Entrenamiento (Train Loss)', color='#D62728', lw=2)
            plt.plot(history_val_loss, label='Pérdida Validación (Val Loss)', color='#FF7F0E', lw=2)
            plt.title('Pérdida de Entrenamiento y Validación (EfficientNetV2B3)', pad=15, fontweight='bold')
            plt.xlabel('Épocas', fontweight='bold')
            plt.ylabel('Pérdida', fontweight='bold')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig('training_loss_sota.png', dpi=300)
            print("Guardado: training_loss_sota.png (Curva de Pérdida)")
            plt.close()
            
        if history_acc:
            plt.figure(figsize=(10, 6))
            plt.plot(history_acc, label='Precisión Entrenamiento (Train Acc)', color='#1F77B4', lw=2)
            plt.plot(history_val_acc, label='Precisión Validación (Val Acc)', color='#2CA02C', lw=2)
            val_acc_str = f"{history_val_acc[-1]*100:.2f}%" if history_val_acc else "N/D"
            plt.title(f'Precisión de Entrenamiento y Validación (Final Val: {val_acc_str})', pad=15, fontweight='bold')
            plt.xlabel('Épocas', fontweight='bold')
            plt.ylabel('Precisión', fontweight='bold')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig('accuracy_sota.png', dpi=300)
            print("Guardado: accuracy_sota.png (Curva de Precisión)")
            plt.close()
    except Exception as e:
        print(f"Error al graficar curvas de entrenamiento: {e}")

def main():
    # Graficar curvas de entrenamiento primero
    plot_training_curves()
    
    print("\nCargando resultados de evaluación SOTA...")
    data = load_data()
    if data is None:
        return
    
    y_true, y_pred_cnn, y_pred_probs, class_labels = data
    
    print("\nGenerando gráficos para el trabajo de investigación (Alta Resolución DPI=300)...")
    
    plot_confusion_matrix(y_true, y_pred_cnn, class_labels, 
                          title="Matriz de Confusión: Modelo Principal (EfficientNetV2B3)", 
                          filename="paper_cm_sota.png")
    plot_roc_curves(y_true, y_pred_probs, class_labels)
    plot_precision_recall_curves(y_true, y_pred_probs, class_labels)
    plot_metrics_bar_chart(y_true, y_pred_cnn, class_labels)
    
    print("\n¡Todos los gráficos estadísticos han sido generados exitosamente!")

if __name__ == "__main__":
    main()
