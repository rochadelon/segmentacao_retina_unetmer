from src.models.train_model import train
from src.models.evaluate_model import evaluate
import os

def main():
    print("Iniciando fluxo modular de segmentação de retina...")
    
    # 1. Treinamento
    # model, history = train()
    
    # 2. Avaliação (se o modelo existir)
    from src.config import BEST_MODEL_PATH
    if os.path.exists(BEST_MODEL_PATH):
        evaluate(BEST_MODEL_PATH)
    else:
        print(f"Modelo {BEST_MODEL_PATH} não encontrado. Execute o treinamento primeiro.")

if __name__ == "__main__":
    main()
