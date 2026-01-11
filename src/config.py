import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
NOTEBOOKS_DIR = os.path.join(BASE_DIR, 'notebooks')

# Dataset paths
DATASET_PATH = DATA_DIR
PASTA_TREINAMENTO = os.path.join(DATASET_PATH, 'train')
PASTA_TESTE = os.path.join(DATASET_PATH, 'test')

PASTA_IMG_TREINO = os.path.join(PASTA_TREINAMENTO, 'image')
PASTA_MASK_TREINO = os.path.join(PASTA_TREINAMENTO, 'mask')

PASTA_IMG_TESTE = os.path.join(PASTA_TESTE, 'image')
PASTA_MASK_TESTE = os.path.join(PASTA_TESTE, 'mask')

# Model configuration
IMAGE_SIZE = (128, 128)
INPUT_SHAPE = (128, 128, 3)
NUM_CLASSES = 1
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 1e-4

# Model names
MODEL_NAME = 'unetmer_retina'
BEST_MODEL_PATH = os.path.join(NOTEBOOKS_DIR, f"{MODEL_NAME}_best.h5")
