import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def plot_unetmer_training_history(history):
    if history is None or not hasattr(history, 'history') or not history.history:
        print("Histórico de treinamento não disponível.")
        return

    metrics_to_plot = ['loss', 'dice_coef', 'binary_accuracy', 'recall', 'precision']
    available = []
    for m in metrics_to_plot:
        # Check for various keras naming conventions
        for suffix in ['', '_1', '_2']:
            name = m + suffix
            if name in history.history and f'val_{name}' in history.history:
                available.append((name, m.capitalize()))
                break

    n = len(available)
    if n == 0: return
    
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 4*rows))
    if n == 1: axes = np.array([axes])
    axes = axes.flatten()

    for i, (name, label) in enumerate(available):
        axes[i].plot(history.history[name], label='Treino')
        axes[i].plot(history.history[f'val_{name}'], label='Validação')
        axes[i].set_title(label)
        axes[i].set_xlabel('Época')
        axes[i].legend()

    for i in range(n, len(axes)): fig.delaxes(axes[i])
    plt.tight_layout()
    plt.show()

def visualize_predictions(model, generator, num_samples=5, limiar=0.5):
    try:
        x_batch, y_batch = next(iter(generator))
        preds = model.predict(x_batch)
        num_to_show = min(num_samples, len(x_batch))
        
        fig, axes = plt.subplots(num_to_show, 4, figsize=(20, 5 * num_to_show))
        if num_to_show == 1: axes = np.expand_dims(axes, axis=0)

        for i in range(num_to_show):
            axes[i, 0].imshow(x_batch[i]); axes[i, 0].set_title('Original'); axes[i, 0].axis('off')
            axes[i, 1].imshow(y_batch[i,:,:,0], cmap='gray'); axes[i, 1].set_title('Real'); axes[i, 1].axis('off')
            im = axes[i, 2].imshow(preds[i,:,:,0], cmap='viridis', vmin=0, vmax=1)
            axes[i, 2].set_title('Probabilidade'); axes[i, 2].axis('off'); fig.colorbar(im, ax=axes[i, 2])
            axes[i, 3].imshow(preds[i,:,:,0] > limiar, cmap='gray'); axes[i, 3].set_title('Binarizada'); axes[i, 3].axis('off')
        
        plt.tight_layout(); plt.show()
    except Exception as e:
        print(f"Erro na visualização: {e}")

def plot_confusion_matrix_batch(y_true, y_pred, limiar=0.5):
    y_t = (y_true.flatten() > 0.5).astype(int)
    y_p = (y_pred.flatten() > limiar).astype(int)
    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Fundo', 'Vaso'])
    disp.plot(cmap='Blues')
    plt.title(f'Matriz de Confusão (Limiar={limiar})')
    plt.show()
