# 🚀 Guia Rápido: Configurar VSCode para Jupyter Notebooks

## Problema: "ModuleNotFoundError: No module named 'pandas'"

Este erro acontece quando o VSCode não está usando o interpretador Python correto (o do ambiente virtual).

## ✅ Solução Passo a Passo:

### 1. Abrir o Notebook no VSCode
- Abra o arquivo `notebooks/04-Final-Pipeline.ipynb` no VSCode

### 2. Selecionar o Interpretador Correto
1. **No canto superior direito** do notebook, clique em **"Select Kernel"**
2. Escolha **"Python Environments..."**
3. Selecione o interpretador do seu ambiente virtual:
   - **Windows**: `./venv/Scripts/python.exe`
   - **Linux/Mac**: `./venv/bin/python`

### 3. Verificar se Funcionou
- O interpretador deve aparecer no canto superior direito
- Deve mostrar algo como: `Python 3.x.x ('venv': venv) ./venv/Scripts/python.exe`

### 4. Executar o Notebook
- Agora execute **"Run All"** ou execute célula por célula
- Não deve mais dar erro de importação

## 🔧 Solução Alternativa (se não funcionar):

### Método 1: Command Palette
1. Pressione `Ctrl+Shift+P` (Windows) ou `Cmd+Shift+P` (Mac)
2. Digite: `Python: Select Interpreter`
3. Selecione o interpretador do `./venv/Scripts/python.exe`

### Método 2: Reiniciar VSCode
1. Feche o VSCode completamente
2. Reabra o projeto
3. Siga os passos 1-3 acima

### Método 3: Verificar se o ambiente virtual está ativado no terminal integrado
1. Abra o terminal integrado no VSCode (`Ctrl+` ` )
2. Você deve ver `(venv)` no início da linha de comando
3. Se não vir, ative manualmente: `venv\Scripts\activate` (Windows)

## ✅ Como Saber que Está Funcionando:
- O canto superior direito mostra o caminho do venv
- Não há erros de importação ao executar as células
- O terminal integrado mostra `(venv)` no prompt

## 🎯 Resultado Esperado:
Depois da configuração correta, você deve conseguir executar o notebook completo sem erros e gerar os arquivos de submissão em `submissions/`.