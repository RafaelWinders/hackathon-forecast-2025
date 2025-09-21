# Guia de Execução - Submissão 3 Refatorada

## Ordem de Execução dos Notebooks

Execute os notebooks **nesta ordem específica** no diretório `notebooks_sub4/`:

### 1. Notebook 10 - Engenharia de Features Avançada
```bash
cd notebooks_sub4
../venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute 10-Engenharia-Features-Avancada.ipynb --inplace
```
- **Tempo estimado**: 5-10 minutos
- **Gera**: `train_features.parquet`, `validation_features.parquet`
- **Correções aplicadas**:
  - Target encoding sem data leakage
  - Nova feature `semanas_sem_venda_consecutivas`
  - Código modularizado

### 2. Notebook 11 - Treinamento Modelo Classificação
```bash
../venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute 11-Treinamento-Modelo-Classificacao.ipynb --inplace
```
- **Tempo estimado**: 15-20 minutos
- **Gera**: `lgbm_classifier_OTIMIZADO.pkl`
- **Correções aplicadas**: Análise Precision-Recall para dados desbalanceados

### 3. Notebook 11b - Otimização Threshold WMAPE
```bash
../venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute 11b-Otimizacao-Threshold-WMAPE.ipynb --inplace
```
- **Tempo estimado**: 5 minutos
- **Gera**: `best_threshold_estrategico.pkl`
- **Correções aplicadas**: Seleção estratégica de threshold (5-10% taxa positivos)

### 4. Notebook 12 - Treinamento Modelo Regressão
```bash
../venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute 12-Treinamento-Modelo-Regressao-Vendas.ipynb --inplace
```
- **Tempo estimado**: 15-20 minutos
- **Gera**: `lgbm_regressor_OTIMIZADO_MAE.pkl`, `quantis_clipping.pkl`
- **Correções aplicadas**: Objetivo L1/MAE para melhor correlação com WMAPE

### 5. Notebook 13 - Pipeline Final
```bash
../venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute 13-Pipeline-Final-Dois-Estagios.ipynb --inplace
```
- **Tempo estimado**: 10-15 minutos
- **Gera**: `submission_3.parquet` (arquivo final de submissão)
- **Correções aplicadas**: Pipeline modular com funções limpas

## Verificação Rápida dos Resultados

Após executar todos os notebooks:

```bash
# Verificar se todos os arquivos foram gerados
dir ..\data\submissao3\*.pkl
dir ..\data\submissao3\*.parquet

# Verificar tamanho da submissão
../venv/Scripts/python.exe -c "import pandas as pd; df=pd.read_parquet('../data/submissao3/submission_3.parquet'); print(f'Submissão: {df.shape}'); print(f'Previsões > 0: {(df.vendas > 0).sum()} ({(df.vendas > 0).mean()*100:.1f}%)')"
```

## Principais Melhorias Implementadas

1. **Data Leakage Corrigido**: Target encoding calculado apenas com dados de treino
2. **Feature Crítica Adicionada**: `semanas_sem_venda_consecutivas` para melhor classificação
3. **Objetivo MAE**: Regressão com L1 loss para melhor proxy do WMAPE
4. **Threshold Estratégico**: Seleção baseada em taxa de positivos (5-10%)
5. **Código Modular**: Eliminação de funções monolíticas
6. **Clipping por Quantis**: Prevenção de outliers baseada em distribuição histórica

## Monitoramento Durante Execução

Para acompanhar o progresso:

```bash
# Ver logs em tempo real (em outro terminal)
tail -f *.log

# Verificar uso de memória
wmic process where name="python.exe" get WorkingSetSize,CommandLine
```

## Troubleshooting

Se algum notebook falhar:

1. **Erro de memória**: Reiniciar kernel e tentar novamente
2. **Arquivo não encontrado**: Verificar se notebook anterior foi executado
3. **Import error**: Verificar se ambiente virtual está ativado

## Resultado Esperado

Após execução completa, você terá:
- Arquivo de submissão: `data/submissao3/submission_3.parquet`
- Modelos treinados salvos em `data/submissao3/`
- Métricas de validação impressas em cada notebook

**IMPORTANTE**: Todos os arquivos sobrescreverão a submissão 3 atual conforme solicitado.