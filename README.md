---
title: UNetMER - Segmentação de Vasos da Retina
emoji: 👁️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "6.0.1"
app_file: app.py
pinned: false
---

# 🔬 UNetMER - Segmentação de Vasos da Retina

![Demo](Video Project 6.mp4)

Este projeto implementa uma arquitetura **UNetMER** (U-Net with Mobile Encoder and Refinement) para segmentação automática de vasos sanguíneos em imagens de fundo de olho (retina). O modelo utiliza convoluções separáveis para eficiência, módulos de refinamento para detecção de bordas, e mecanismos de atenção espacial.

## 🎯 Demonstração

![Demo](Video Project 6.mp4)

A interface Gradio permite upload de imagens de retina e ajuste dinâmico do limiar de sensibilidade, exibindo:
- **Máscara Binária**: Vasos detectados
- **Mapa de Probabilidade**: Confiança do modelo (heatmap)
- **Sobreposição**: Vasos destacados sobre a imagem original

## 📁 Estrutura do Projeto

```
segmentacao_retina_unetmer/
├── src/
│   ├── config.py                 # Configurações globais (paths, hiperparâmetros)
│   ├── data/
│   │   ├── data_processing.py    # Utilitários (hashing, duplicatas)
│   │   └── data_loader.py        # AugmentedDataGenerator para treinamento
│   ├── models/
│   │   ├── unetmer.py            # Arquitetura UNetMER + métricas customizadas
│   │   ├── train_model.py        # Script de treinamento
│   │   └── evaluate_model.py     # Avaliação do modelo
│   └── visualization/
│       └── visualize.py          # Plotagem de histórico e predições
├── notebooks/
│   ├── notebook_Segmentação_Retina.ipynb  # Notebook original
│   └── notebook_Retina_Modular.ipynb       # Notebook refatorado (usa src/)
├── data/                         # Datasets (train/test)
├── app.py                        # Interface Gradio
├── test_inference.py             # Script de diagnóstico
└── main.py                       # Entry point do pipeline
```

## 🚀 Instalação e Uso

### 1️⃣ Clonar o repositório
```bash
git clone https://huggingface.co/spaces/adsrocha/segmentacao_retina_unetmer
cd segmentacao_retina_unetmer
```

### 2️⃣ Instalar dependências
```bash
pip install -r requirements.txt
```

### 3️⃣ Executar a aplicação Gradio
```bash
python app.py
```
Acesse `http://127.0.0.1:7860` no navegador.

### 4️⃣ Testar inferência (diagnóstico)
```bash
python test_inference.py
```
Os resultados serão salvos em `test_results/`.

### 5️⃣ Treinar o modelo
```bash
python main.py
```
Ou use o notebook modular:
```bash
jupyter notebook notebooks/notebook_Retina_Modular.ipynb
```

## 🧠 Arquitetura UNetMER

### Componentes principais:
- **Mobile Encoder Blocks**: Convoluções separáveis (Depthwise Separable) para eficiência computacional
- **Spatial Attention**: Mecanismo de atenção que destaca regiões importantes
- **Refinement Modules**: Detectores de borda multi-escala (filtros 3x3 e 5x5)
- **Loss Function**: Combinação de Binary Cross-Entropy + Dice Loss

### Métricas de avaliação:
- Dice Coefficient
- Binary Accuracy
- Precision
- Recall

## 🛠️ Configurações

Edite `src/config.py` para ajustar:
- Tamanho da imagem: `IMAGE_SIZE = (128, 128)`
- Batch size: `BATCH_SIZE = 8`
- Learning rate: `LEARNING_RATE = 1e-4`
- Épocas: `EPOCHS = 50`

## 🩺 Aplicações Médicas

A segmentação automática de vasos da retina é crucial para:
- **Diagnóstico de Retinopatia Diabética**: Identificação de microaneurismas e exsudatos
- **Detecção de Glaucoma**: Análise da relação vaso-disco óptico
- **Oclusões Vasculares**: Mapeamento de bloqueios arteriais/venosos
- **Triagem em larga escala**: Redução de carga de trabalho para oftalmologistas

## � Características Técnicas

| Característica | Descrição |
|----------------|-----------|
| **Input Shape** | 128x128x3 (RGB) |
| **Output** | 128x128x1 (Máscara binária) |
| **Parâmetros totais** | ~6.45M |
| **Parâmetros treináveis** | ~6.44M |
| **Framework** | TensorFlow 2.x / Keras |
| **Augmentação** | Rotação, flip, zoom, ajuste de brilho |

## 🔧 Solução de Problemas

### Erro de carregamento do modelo
O app implementa uma estratégia robusta:
1. Tenta carregar o modelo completo (.h5)
2. Se falhar (erro de Lambda layer), reconstrói a arquitetura e carrega apenas os pesos

### Limiar de segmentação
Use o slider na interface para ajustar:
- **Baixo (0.1-0.3)**: Maior sensibilidade (mais vasos detectados, mais falsos positivos)
- **Médio (0.4-0.6)**: Balanceado
- **Alto (0.7-0.9)**: Maior especificidade (apenas vasos mais evidentes)

## 🤝 Contribuições

Contribuições são bem-vindas! Para reportar bugs ou sugerir melhorias:
1. Abra uma **issue** descrevendo o problema
2. Faça um **fork** do repositório
3. Crie uma **branch** para sua feature (`git checkout -b feature/minha-feature`)
4. Faça **commit** das mudanças (`git commit -m 'Adiciona nova feature'`)
5. Envie um **pull request**

## 📄 Licença

Este projeto está licenciado sob a licença MIT - veja o arquivo [LICENSE](LICENSE) para detalhes.

## 🌟 Agradecimentos

- Dataset: [DRIVE - Digital Retinal Images for Vessel Extraction](https://drive.grand-challenge.org/)
- Arquitetura base: U-Net (Ronneberger et al., 2015)
- Inspiração: MobileNetV2 para encoder eficiente

---

**⭐ Se este projeto foi útil, considere dar uma estrela no repositório!**