# 📤 Guia de Publicação no GitHub

Este guia mostra como publicar o Sotaquezinho no GitHub.

## 🎯 Pré-requisitos

1. Conta no GitHub (crie em https://github.com se não tiver)
2. Git instalado no seu computador
3. Projeto Sotaquezinho já inicializado localmente (✓ Feito!)

## 📝 Passo a Passo

### 1. Criar Repositório no GitHub

1. Acesse https://github.com e faça login
2. Clique no botão **"+"** no canto superior direito
3. Selecione **"New repository"**
4. Preencha os dados:
   - **Repository name**: `sotaquezinho`
   - **Description**: `🇧🇷 Uma LLM brasileira para processamento de linguagem natural em português`
   - **Visibility**: Escolha Public ou Private
   - **NÃO** marque "Initialize this repository with a README" (já temos um!)
   - **NÃO** adicione .gitignore ou license (já temos!)
5. Clique em **"Create repository"**

### 2. Conectar Repositório Local ao GitHub

Após criar o repositório, o GitHub mostrará instruções. Use estas:

```bash
# Navegue até o diretório do projeto
cd /Users/mayconcyprianobatestin/Documents/repositorios/IA/sotaquezinho

# Adicione o remote (substitua SEU-USUARIO pelo seu username do GitHub)
git remote add origin https://github.com/SEU-USUARIO/sotaquezinho.git

# Verifique se o remote foi adicionado
git remote -v
```

### 3. Fazer Push do Código

```bash
# Push para o GitHub
git push -u origin main
```

Se pedir autenticação:
- **Username**: seu username do GitHub
- **Password**: use um Personal Access Token (não a senha da conta)

#### Como criar um Personal Access Token:

1. Vá em GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
2. Clique em "Generate new token (classic)"
3. Dê um nome descritivo (ex: "Sotaquezinho")
4. Selecione os escopos: `repo` (todos os sub-itens)
5. Clique em "Generate token"
6. **COPIE O TOKEN** (você não verá ele novamente!)
7. Use este token como senha ao fazer push

### 4. Verificar Publicação

1. Acesse `https://github.com/SEU-USUARIO/sotaquezinho`
2. Você deve ver todos os arquivos do projeto
3. O README.md será exibido automaticamente na página principal

## 🎨 Melhorias Opcionais

### Adicionar Topics (Tags)

No GitHub, na página do repositório:
1. Clique em "Add topics"
2. Adicione: `llm`, `nlp`, `portuguese`, `machine-learning`, `deep-learning`, `transformer`, `pytorch`, `ai`, `brasil`

### Adicionar Descrição

Na página do repositório, clique no ícone de engrenagem ao lado de "About" e adicione:
- **Description**: `🇧🇷 Uma LLM brasileira para processamento de linguagem natural em português`
- **Website**: (se tiver)
- **Topics**: (já adicionados acima)

### Criar Releases

Quando tiver uma versão estável:

```bash
# Criar uma tag
git tag -a v0.1.0 -m "Primeira versão do Sotaquezinho"

# Push da tag
git push origin v0.1.0
```

Depois no GitHub:
1. Vá em "Releases"
2. Clique em "Create a new release"
3. Selecione a tag v0.1.0
4. Adicione título e descrição
5. Publique!

### Adicionar GitHub Actions (CI/CD)

Crie `.github/workflows/tests.yml`:

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: '3.9'
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
    - name: Run tests
      run: |
        python tests/test_tokenizer.py
```

## 🔄 Atualizações Futuras

Quando fizer mudanças no código:

```bash
# Adicionar mudanças
git add .

# Commit
git commit -m "Descrição das mudanças"

# Push
git push origin main
```

## 🌟 Promover o Projeto

### README Badges

Adicione badges ao README.md:

```markdown
![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-alpha-orange.svg)
```

### Compartilhar

- Compartilhe no LinkedIn
- Poste no Twitter/X com hashtags: #LLM #NLP #MachineLearning #Brasil
- Compartilhe em comunidades de IA brasileiras
- Adicione ao seu portfólio

## 📊 Estatísticas

Após publicar, você pode:
- Ver quantas pessoas visitaram o repositório
- Ver quantas estrelas recebeu
- Ver quem fez fork
- Acompanhar issues e pull requests

## 🆘 Problemas Comuns

### Erro: "remote origin already exists"

```bash
git remote remove origin
git remote add origin https://github.com/SEU-USUARIO/sotaquezinho.git
```

### Erro: "failed to push some refs"

```bash
git pull origin main --rebase
git push origin main
```

### Erro de autenticação

Use Personal Access Token em vez da senha da conta.

## ✅ Checklist Final

Antes de publicar, verifique:

- [ ] README.md está completo e bem formatado
- [ ] LICENSE está presente
- [ ] .gitignore está configurado corretamente
- [ ] Código está funcionando
- [ ] Documentação está clara
- [ ] Exemplos estão incluídos
- [ ] Não há informações sensíveis (senhas, tokens, etc.)

## 🎉 Pronto!

Seu projeto Sotaquezinho agora está no GitHub e disponível para o mundo!

---

**Próximos passos sugeridos:**
1. Adicionar mais exemplos de uso
2. Criar notebooks Jupyter com tutoriais
3. Adicionar mais testes
4. Melhorar a documentação
5. Criar um site/página do projeto
6. Publicar no PyPI (para instalação via pip)

Boa sorte com o Sotaquezinho! 🇧🇷🚀