import gradio as gr
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import os
import sys

# Add root to sys.path to allow importing from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))

from src.config import BEST_MODEL_PATH, INPUT_SHAPE, PASTA_IMG_TESTE
from src.models.unetmer import dice_coef, dice_loss, bce_dice_loss

# --- Configurações ---
MODEL_PATH = BEST_MODEL_PATH # Synced with src/config.py

# --- Carregamento do Modelo ---
print("Carregando modelo...")
def load_model_robust(model_path):
    try:
        # Tentativa 1: Carregamento do modelo completo
        model = tf.keras.models.load_model(model_path, compile=False, safe_mode=False)
        print("Modelo completo carregado com sucesso via load_model!")
        return model
    except Exception as e:
        print(f"Erro ao carregar modelo completo: {e}")
        print("Tentando carregar apenas os pesos na arquitetura definida...")
        try:
            from src.models.unetmer import unetmer_model
            model = unetmer_model(input_size=INPUT_SHAPE)
            model.load_weights(model_path)
            print("Pesos carregados com sucesso na arquitetura!")
            return model
        except Exception as e2:
            print(f"Erro crítico: Não foi possível carregar nem os pesos: {e2}")
            return None

model = load_model_robust(MODEL_PATH)

# --- Funções de Processamento ---

def preprocess_image(image):
    """
    Prepara a imagem de entrada para o modelo.
    """
    if image is None:
        return None, None
    
    # Converter para array numpy se não for
    image = np.array(image)
    
    # Redimensionar para o tamanho esperado pelo modelo (128x128)
    # cv2.resize espera (largura, altura)
    h, w = INPUT_SHAPE[:2]
    image_resized = cv2.resize(image, (w, h))
    
    # Normalização: Converter para float e escalar para [0, 1]
    image_norm = image_resized.astype(np.float32) / 255.0
    
    # Adicionar dimensão do batch: (1, H, W, 3)
    input_tensor = np.expand_dims(image_norm, axis=0)
    
    return input_tensor, image_resized

def postprocess_mask(pred_mask, threshold=0.5):
    """
    Processa a máscara predita para visualização.
    """
    # A saída do modelo tem shape (1, H, W, 1)
    mask = pred_mask[0, :, :, 0]
    
    # Diagnostic checking
    print(f"Estatísticas da predição: min={mask.min():.4f}, max={mask.max():.4f}, média={mask.mean():.4f}, threshold={threshold}")
    
    # Aplicar limiar (threshold) para binarizar a máscara
    mask_binary = (mask > threshold).astype(np.uint8) * 255
    
    return mask_binary, mask

def predict_segmentation(image, threshold):
    """
    Função principal chamada pelo Gradio.
    """
    if model is None:
        return None, None, None
    
    # 1. Preprocessamento
    input_tensor, image_resized = preprocess_image(image)
    if input_tensor is None:
        return None, None, None
    
    # 2. Inferência
    prediction = model.predict(input_tensor, verbose=0)
    
    # 3. Pós-processamento
    mask_binary, raw_mask = postprocess_mask(prediction, threshold)
    
    # 4. Criar visualizações
    
    # Heatmap (Mapa de Probabilidade)
    heatmap = (raw_mask * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) # Gradio espera RGB
    
    # Sobreposição (Overlay)
    # Pintar a máscara de verde na sobreposição
    mask_overlay = np.zeros_like(image_resized)
    mask_overlay[:, :, 1] = mask_binary  # Canal verde
    
    # Misturar imagem original com a máscara
    overlay = cv2.addWeighted(image_resized, 0.7, mask_overlay, 0.3, 0)
    
    return mask_binary, heatmap_colored, overlay

# --- Interface Gradio ---

title = "Segmentação de Vasos da Retina (UNetMER)"
description = """
Esta aplicação utiliza a arquitetura **UNetMER** para segmentar vasos sanguíneos em imagens de fundo de olho (retina).
Ajuste o **Limiar de Sensibilidade** para ver mais ou menos detalhes dos vasos detectados.
"""

demo = gr.Interface(
    fn=predict_segmentation,
    inputs=[
        gr.Image(label="Imagem de Entrada (Retina)"),
        gr.Slider(minimum=0.01, maximum=0.99, value=0.5, label="Limiar de Sensibilidade (Threshold)")
    ],
    outputs=[
        gr.Image(label="Máscara Binária"),
        gr.Image(label="Mapa de Probabilidade (Heatmap)"),
        gr.Image(label="Sobreposição (Overlay)")
    ],
    title=title,
    description=description,
    examples=[[os.path.join(PASTA_IMG_TESTE, "0.png"), 0.5]] if os.path.exists(PASTA_IMG_TESTE) else None
)

if __name__ == "__main__":
    demo.launch(share=False)