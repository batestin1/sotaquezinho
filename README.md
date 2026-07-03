# 🇧🇷 Sotaquezinho - LLM Brasileira

Uma Large Language Model (LLM) desenvolvida em português brasileiro, inspirada no IBM Granite, focada em compreender e gerar texto com o jeitinho brasileiro.

## 📋 Sobre o Projeto

Sotaquezinho é uma LLM de código aberto projetada para:
- Compreender nuances do português brasileiro
- Gerar texto natural e contextualizado
- Ser treinada com dados em português
- Servir como base para aplicações de IA em português

## 🏗️ Arquitetura

O modelo é baseado em uma arquitetura Transformer com as seguintes características:
- Encoder-Decoder architecture
- Multi-head attention
- Positional encoding
- Layer normalization
- Feed-forward networks

## 🚀 Instalação

### Pré-requisitos
- Python 3.9 ou superior
- pip
- virtualenv (recomendado)

### Passos de Instalação

1. Clone o repositório:
```bash
git clone https://github.com/seu-usuario/sotaquezinho.git
cd sotaquezinho
```

2. Crie e ative um ambiente virtual:
```bash
python -m venv venv
source venv/bin/activate  # No Windows: venv\Scripts\activate
```

3. Instale as dependências:
```bash
pip install -r requirements.txt
```

## 💻 Como Usar

### Uso Básico

```python
from sotaquezinho import Sotaquezinho

# Inicializar o modelo
modelo = Sotaquezinho()

# Gerar texto
prompt = "O Brasil é um país"
resposta = modelo.gerar(prompt, max_tokens=100)
print(resposta)
```

### Treinamento

```bash
# Treinar com dataset padrão
python scripts/train.py --dataset data/corpus_pt.txt --epochs 10

# Treinar com configurações customizadas
python scripts/train.py --dataset seu_dataset.txt --epochs 20 --batch_size 32 --learning_rate 0.001
```

### Inferência

```bash
# Modo interativo
python scripts/inference.py --interactive

# Gerar texto a partir de um prompt
python scripts/inference.py --prompt "Era uma vez" --max_tokens 200
```

## 📁 Estrutura do Projeto

```
sotaquezinho/
├── README.md
├── requirements.txt
├── setup.py
├── .gitignore
├── data/
│   ├── corpus_pt.txt
│   └── vocab.json
├── models/
│   ├── __init__.py
│   ├── transformer.py
│   ├── attention.py
│   └── embeddings.py
├── scripts/
│   ├── train.py
│   ├── inference.py
│   └── preprocess.py
├── utils/
│   ├── __init__.py
│   ├── tokenizer.py
│   └── data_loader.py
├── tests/
│   ├── test_model.py
│   └── test_tokenizer.py
└── checkpoints/
    └── .gitkeep
```

## 🔧 Configuração

O modelo pode ser configurado através do arquivo `config.yaml`:

```yaml
model:
  vocab_size: 50000
  d_model: 512
  num_heads: 8
  num_layers: 6
  d_ff: 2048
  max_seq_length: 512
  dropout: 0.1

training:
  batch_size: 32
  learning_rate: 0.0001
  epochs: 10
  warmup_steps: 4000
```

## 📊 Performance

| Métrica | Valor |
|---------|-------|
| Perplexity | TBD |
| BLEU Score | TBD |
| Parâmetros | ~100M |

## 🤝 Contribuindo

Contribuições são bem-vindas! Por favor:

1. Faça um fork do projeto
2. Crie uma branch para sua feature (`git checkout -b feature/MinhaFeature`)
3. Commit suas mudanças (`git commit -m 'Adiciona MinhaFeature'`)
4. Push para a branch (`git push origin feature/MinhaFeature`)
5. Abra um Pull Request

## 📝 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.

## 👥 Autores

- Seu Nome - Desenvolvimento inicial

## 🙏 Agradecimentos

- Inspirado no IBM Granite
- Comunidade de IA brasileira
- Contribuidores do projeto

## 📧 Contato

Para dúvidas ou sugestões, abra uma issue no GitHub.

---

Feito com ❤️ e ☕ no Brasil