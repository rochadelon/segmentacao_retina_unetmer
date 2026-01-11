import os
import tensorflow as tf
from src.config import *
from src.data.data_loader import criar_geradores
from src.models.unetmer import unetmer_model, compile_unetmer

def get_callbacks(model_name=MODEL_NAME):
    return [
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(BEST_MODEL_PATH, monitor='val_dice_coef', mode='max', save_best_only=True, verbose=1),
        tf.keras.callbacks.TensorBoard(log_dir=f'./logs/{model_name}', histogram_freq=1)
    ]

def train():
    print("Criando geradores...")
    geradores = criar_geradores(PASTA_IMG_TREINO, PASTA_MASK_TREINO, PASTA_IMG_TESTE, PASTA_MASK_TESTE, BATCH_SIZE, IMAGE_SIZE)
    
    if 'treino' not in geradores or 'teste' not in geradores:
        print("Erro: Geradores não criados.")
        return None, None

    print("Instanciando UNetMER...")
    model = unetmer_model(input_size=INPUT_SHAPE, num_classes=NUM_CLASSES)
    model = compile_unetmer(model, learning_rate=LEARNING_RATE)
    
    print("Iniciando treinamento...")
    history = model.fit(
        geradores['treino'],
        epochs=EPOCHS,
        validation_data=geradores['teste'],
        callbacks=get_callbacks()
    )
    
    return model, history

if __name__ == '__main__':
    train()
