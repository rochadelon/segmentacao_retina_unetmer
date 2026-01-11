import tensorflow as tf
from src.config import *
from src.data.data_loader import criar_geradores
from src.models.unetmer import dice_coef, dice_loss, bce_dice_loss
from src.visualization.visualize import visualize_predictions, plot_confusion_matrix_batch

def evaluate(model_path=BEST_MODEL_PATH):
    custom_objects = {'dice_coef': dice_coef, 'dice_loss': dice_loss, 'bce_dice_loss': bce_dice_loss}
    
    if not os.path.exists(model_path):
        print(f"Modelo não encontrado em {model_path}")
        return

    print(f"Carregando modelo de {model_path}...")
    model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
    
    print("Criando gerador de teste...")
    geradores = criar_geradores(PASTA_IMG_TREINO, PASTA_MASK_TREINO, PASTA_IMG_TESTE, PASTA_MASK_TESTE, BATCH_SIZE, IMAGE_SIZE)
    test_gen = geradores.get('teste')

    if test_gen:
        print("Avaliando...")
        results = model.evaluate(test_gen)
        print(dict(zip(model.metrics_names, results)))
        
        print("Visualizando algumas predições...")
        visualize_predictions(model, test_gen)
    else:
        print("Gerador de teste não disponível.")

if __name__ == '__main__':
    evaluate()
