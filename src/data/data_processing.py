import os
import hashlib
import pandas as pd
from PIL import Image
from collections import defaultdict
from tqdm import tqdm

def calcular_hash(imagem_path):
    """Calcula o hash MD5 de uma imagem para detecção de duplicatas."""
    try:
        with Image.open(imagem_path) as img:
            img = img.convert("L")
            return hashlib.md5(img.tobytes()).hexdigest()
    except Exception as e:
        print(f"Erro ao calcular hash para {imagem_path}: {e}")
        return None

def encontrar_duplicatas(pasta):
    """Encontra imagens duplicadas em uma pasta usando hash MD5."""
    hashes = defaultdict(list)
    if not os.path.exists(pasta):
        print(f"Pasta não encontrada: {pasta}")
        return {}
    
    print(f"Verificando duplicatas em: {pasta}")
    for arquivo in tqdm(os.listdir(pasta)):
        caminho_completo = os.path.join(pasta, arquivo)
        if arquivo.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
            hash_imagem = calcular_hash(caminho_completo)
            if hash_imagem:
                hashes[hash_imagem].append(caminho_completo)
    
    duplicatas = {hash_valor: arquivos for hash_valor, arquivos in hashes.items() if len(arquivos) > 1}
    return duplicatas

def sumario_coluna(df, coluna):
    """Exibe um sumário estatístico de uma coluna do DataFrame."""
    print(f"\n--- Sumário da coluna: {coluna} ---")
    print(df[coluna].describe())
    if df[coluna].dtype == 'object':
        print("\nContagem de valores:")
        print(df[coluna].value_counts())

def df_imagens(pasta, label):
    """Coleta metadados de imagens para um DataFrame."""
    dados = []
    for arquivo in os.listdir(pasta):
        if arquivo.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
            caminho = os.path.join(pasta, arquivo)
            try:
                with Image.open(caminho) as img:
                    dados.append({
                        'arquivo': arquivo,
                        'caminho': caminho,
                        'label': label,
                        'largura': img.width,
                        'altura': img.height,
                        'modo': img.mode,
                        'pixels': img.width * img.height
                    })
            except Exception as e:
                print(f"Erro ao ler {arquivo}: {e}")
    return pd.DataFrame(dados)
