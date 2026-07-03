# 🚀 Guia Rápido - Sotaquezinho

Este guia vai te ajudar a começar rapidamente com o Sotaquezinho.

## 📦 Instalação Rápida

### 1. Clone o Repositório

```bash
git clone https://github.com/seu-usuario/sotaquezinho.git
cd sotaquezinho
```

### 2. Crie o Ambiente Virtual

```bash
# Criar ambiente virtual
python -m venv venv

# Ativar no Linux/Mac
source venv/bin/activate

# Ativar no Windows
venv\Scripts\activate
```

### 3. Instale as Dependências

```bash
pip install -r requirements.txt
```

## 🎯 Uso Básico

### Preparar Dados

1. Coloque seu corpus de texto em português no arquivo `data/corpus_pt.txt`
2. O modelo irá construir o vocabulário automaticamente no primeiro treino

Exemplo de corpus:
```
O Brasil é um país tropical com uma rica diversidade cultural.
A língua portuguesa falada no Brasil tem características únicas.
Nossa culinária é uma mistura de influências indígenas, africanas e europeias.
```

### Treinar o Modelo

```bash
# Treinamento básico
python scripts/train.py --dataset data/corpus_pt.txt --epochs 10

# Treinamento com configurações customizadas
python scripts/train.py \
    --dataset data/corpus_pt.txt \
    --epochs 20 \
    --batch_size 32 \
    --learning_rate 0.0001
```

### Gerar Texto

```bash
# Modo interativo (recomendado para testar)
python scripts/inference.py --interactive

# Gerar texto a partir de um prompt
python scripts/inference.py \
    --prompt "O Brasil é um país" \
    --max_tokens 100 \
    --temperature 0.8
```

## 🎨 Exemplos de Uso

### Exemplo 1: Modo Interativo

```bash
python scripts/inference.py --interactive
```

```
🇧🇷 Prompt: Era uma vez
💭 Gerando...
✨ Resposta:
Era uma vez um pequeno vilarejo no interior do Brasil, onde as pessoas viviam em harmonia...
```

### Exemplo 2: Geração com Parâmetros

```bash
python scripts/inference.py \
    --prompt "A inteligência artificial" \
    --max_tokens 150 \
    --temperature 0.9 \
    --top_k 50 \
    --top_p 0.95
```

### Exemplo 3: Geração Mais Determinística

```bash
python scripts/inference.py \
    --prompt "Python é uma linguagem" \
    --max_tokens 100 \
    --temperature 0.3
```

## ⚙️ Configuração

### Arquivo config.yaml

Você pode ajustar diversos parâmetros no arquivo `config.yaml`:

```yaml
model:
  vocab_size: 50000      # Tamanho do vocabulário
  d_model: 512           # Dimensão do modelo
  num_heads: 8           # Número de cabeças de atenção
  num_layers: 6          # Número de camadas

training:
  batch_size: 32         # Tamanho do batch
  learning_rate: 0.0001  # Taxa de aprendizado
  epochs: 10             # Número de épocas

inference:
  max_new_tokens: 200    # Tokens máximos a gerar
  temperature: 0.8       # Criatividade (0.1-2.0)
  top_k: 50             # Top-k sampling
  top_p: 0.95           # Nucleus sampling
```

## 📊 Monitoramento

### Durante o Treinamento

O treinamento mostra:
- Loss atual
- Learning rate
- Progresso por época
- Tempo estimado

```
Época 1/10
Treinando: 100%|████████| 1000/1000 [10:23<00:00, loss=2.3456, lr=0.000100]
Época 1 concluída | Loss médio: 2.3456
```

### Checkpoints

Os checkpoints são salvos em `checkpoints/`:
- `checkpoint_epoch_N.pt` - Checkpoint de cada época
- `best_model.pt` - Melhor modelo baseado no loss

## 🔧 Solução de Problemas

### Erro: CUDA out of memory

Reduza o batch_size no config.yaml:
```yaml
training:
  batch_size: 16  # ou menor
```

### Erro: Vocabulário não encontrado

Certifique-se de que o arquivo de treino existe antes de treinar:
```bash
ls data/corpus_pt.txt
```

### Modelo gerando texto repetitivo

Ajuste os parâmetros de geração:
```bash
python scripts/inference.py \
    --prompt "seu prompt" \
    --temperature 1.0 \
    --repetition_penalty 1.5
```

## 📚 Próximos Passos

1. **Colete mais dados**: Quanto mais texto em português, melhor o modelo
2. **Ajuste hiperparâmetros**: Experimente diferentes configurações
3. **Treine por mais tempo**: Mais épocas geralmente melhoram o resultado
4. **Fine-tune**: Use um modelo pré-treinado e ajuste para sua tarefa específica

## 💡 Dicas

- **Dados de qualidade**: Use textos bem escritos em português
- **Diversidade**: Inclua diferentes estilos e tópicos
- **Paciência**: Treinar LLMs leva tempo
- **GPU**: Use GPU se disponível para treinar mais rápido
- **Experimente**: Teste diferentes prompts e parâmetros

## 🆘 Precisa de Ajuda?

- Abra uma issue no GitHub
- Consulte a documentação completa no README.md
- Veja exemplos na pasta `examples/` (em breve)

---

Feito com ❤️ e ☕ no Brasil