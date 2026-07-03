# 🔧 Guia de Instalação Completo

Este guia detalha todos os passos para instalar e configurar o Sotaquezinho.

## 📋 Requisitos do Sistema

### Hardware Mínimo
- **CPU**: Processador moderno (Intel i5/AMD Ryzen 5 ou superior)
- **RAM**: 8GB (16GB recomendado)
- **Armazenamento**: 5GB de espaço livre
- **GPU** (opcional): NVIDIA com CUDA para treinamento mais rápido

### Software
- **Python**: 3.9, 3.10 ou 3.11
- **pip**: Gerenciador de pacotes Python
- **Git**: Para clonar o repositório
- **CUDA** (opcional): Para usar GPU NVIDIA

## 🚀 Instalação Passo a Passo

### 1. Verificar Python

```bash
# Verificar versão do Python
python --version
# ou
python3 --version

# Deve mostrar Python 3.9.x, 3.10.x ou 3.11.x
```

Se não tiver Python instalado:
- **Windows**: Baixe de https://www.python.org/downloads/
- **macOS**: `brew install python@3.11`
- **Linux**: `sudo apt install python3.11 python3.11-venv`

### 2. Clonar o Repositório

```bash
# Clone o repositório
git clone https://github.com/SEU-USUARIO/sotaquezinho.git

# Entre no diretório
cd sotaquezinho
```

### 3. Criar Ambiente Virtual

**Por que usar ambiente virtual?**
- Isola as dependências do projeto
- Evita conflitos com outros projetos
- Facilita o gerenciamento de versões

```bash
# Criar ambiente virtual
python -m venv venv

# Ativar no Linux/macOS
source venv/bin/activate

# Ativar no Windows (CMD)
venv\Scripts\activate.bat

# Ativar no Windows (PowerShell)
venv\Scripts\Activate.ps1
```

Você saberá que está ativo quando ver `(venv)` no início da linha do terminal.

### 4. Atualizar pip

```bash
# Atualizar pip para a versão mais recente
pip install --upgrade pip
```

### 5. Instalar Dependências

```bash
# Instalar todas as dependências
pip install -r requirements.txt
```

Isso instalará:
- PyTorch (framework de deep learning)
- Transformers (biblioteca da Hugging Face)
- NumPy (computação numérica)
- Pandas (manipulação de dados)
- E outras dependências necessárias

**Nota**: A instalação pode levar alguns minutos, especialmente o PyTorch.

### 6. Verificar Instalação

```bash
# Testar importação
python -c "import torch; print(f'PyTorch {torch.__version__} instalado com sucesso!')"

# Verificar CUDA (se tiver GPU NVIDIA)
python -c "import torch; print(f'CUDA disponível: {torch.cuda.is_available()}')"
```

## 🎮 Instalação com GPU (Opcional)

Se você tem uma GPU NVIDIA e quer treinar mais rápido:

### 1. Instalar CUDA Toolkit

Baixe e instale de: https://developer.nvidia.com/cuda-downloads

### 2. Instalar PyTorch com CUDA

```bash
# Desinstalar PyTorch CPU
pip uninstall torch

# Instalar PyTorch com CUDA 11.8 (exemplo)
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

Verifique a versão CUDA compatível em: https://pytorch.org/get-started/locally/

### 3. Verificar

```bash
python -c "import torch; print(f'CUDA disponível: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

## 📦 Instalação para Desenvolvimento

Se você quer contribuir com o projeto:

```bash
# Instalar em modo editável
pip install -e .

# Instalar dependências de desenvolvimento
pip install -r requirements.txt
pip install pytest pytest-cov black flake8 mypy
```

## 🧪 Testar Instalação

Execute os testes para verificar se tudo está funcionando:

```bash
# Executar testes
python tests/test_tokenizer.py
```

Se ver "✓ Todos os testes passaram!", está tudo certo!

## 🎯 Primeiro Uso

### 1. Preparar Dados

Copie seu corpus de texto para `data/corpus_pt.txt` ou use o exemplo:

```bash
# Usar corpus de exemplo
cp data/corpus_exemplo.txt data/corpus_pt.txt
```

### 2. Treinar Modelo (Teste Rápido)

```bash
# Treinamento rápido para testar (1 época)
python scripts/train.py --dataset data/corpus_pt.txt --epochs 1 --batch_size 8
```

### 3. Testar Inferência

```bash
# Modo interativo
python scripts/inference.py --interactive
```

## 🐛 Solução de Problemas

### Erro: "No module named 'torch'"

```bash
pip install torch
```

### Erro: "CUDA out of memory"

Reduza o batch_size no `config.yaml`:
```yaml
training:
  batch_size: 8  # ou menor
```

### Erro: "Permission denied" no Windows

Execute o terminal como Administrador.

### Erro: "Cannot activate virtual environment" no Windows

```powershell
# Permitir execução de scripts
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Erro: "ModuleNotFoundError"

```bash
# Reinstalar dependências
pip install -r requirements.txt --force-reinstall
```

### PyTorch muito lento (sem GPU)

Isso é normal. Para treinar modelos grandes, recomenda-se usar GPU ou serviços em nuvem como:
- Google Colab (gratuito com GPU)
- Kaggle Notebooks (gratuito com GPU)
- AWS, Azure, GCP (pago)

## 🔄 Atualizar o Projeto

```bash
# Atualizar código
git pull origin main

# Atualizar dependências
pip install -r requirements.txt --upgrade
```

## 🗑️ Desinstalar

```bash
# Desativar ambiente virtual
deactivate

# Remover ambiente virtual
rm -rf venv  # Linux/macOS
rmdir /s venv  # Windows

# Remover projeto
cd ..
rm -rf sotaquezinho  # Linux/macOS
rmdir /s sotaquezinho  # Windows
```

## 📚 Próximos Passos

Após a instalação:

1. Leia o [GUIA_RAPIDO.md](GUIA_RAPIDO.md) para uso básico
2. Consulte o [README.md](README.md) para documentação completa
3. Veja exemplos de uso nos scripts
4. Experimente treinar com seus próprios dados

## 🆘 Precisa de Ajuda?

- Abra uma issue no GitHub
- Consulte a documentação do PyTorch: https://pytorch.org/docs/
- Comunidade Python Brasil: https://python.org.br/

---

Boa sorte com o Sotaquezinho! 🇧🇷🚀