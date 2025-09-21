# Submissão 3 - Modelo de Dois Estágios

Este diretório contém todos os artefatos da **terceira estratégia de submissão** baseada no roteiro detalhado para melhoria do modelo.

## 🎯 Estratégia: Modelo de Dois Estágios

### Abordagem
1. **Classificação**: Primeiro modelo decide **SE** vai vender (vendeu = 1 ou 0)
2. **Regressão**: Segundo modelo decide **QUANTO** vai vender (apenas para casos onde vendeu = 1)

### Vantagens
- ✅ Trata corretamente o problema dos zeros (88%+ dos dados)
- ✅ Validação temporal simula cenário real do desafio
- ✅ Features avançadas capturam padrões complexos
- ✅ Pipeline robusto e interpretável

## 📋 Notebooks Implementados

### Fase 1: Fundamentação
- **09-Divisao-Dados-Validacao-Temporal.ipynb**: Validação temporal robusta
- **10-Engenharia-Features-Avancada.ipynb**: Features avançadas para dois estágios

### Fase 2: Modelagem
- **11-Treinamento-Modelo-Classificacao.ipynb**: Modelo de classificação (LGBMClassifier)
- **12-Treinamento-Modelo-Regressao-Vendas.ipynb**: Modelo de regressão (LGBMRegressor)

### Fase 3: Pipeline Final
- **13-Pipeline-Final-Dois-Estagios.ipynb**: Combinação dos modelos e geração de submissão

## 📊 Dados Gerados

### Validação Temporal
- `train_data.parquet`: Dados de treino (semanas 1-47 de 2022)
- `validation_data.parquet`: Dados de validação (últimas 5 semanas de 2022)
- `time_based_validation_metadata.pkl`: Metadados da divisão temporal

### Features Avançadas
- `train_features.parquet`: Treino com features avançadas
- `validation_features.parquet`: Validação com features avançadas
- `advanced_features_metadata.pkl`: Metadados das features criadas

### Modelos Treinados
- `lgbm_classifier.pkl`: Modelo de classificação
- `lgbm_regressor.pkl`: Modelo de regressão
- `classification_features.pkl`: Lista de features utilizadas
- `lgbm_classifier_metadata.pkl`: Metadados do classificador
- `lgbm_regressor_metadata.pkl`: Metadados do regressor

### Importância das Features
- `classification_feature_importance.csv`: Importâncias para classificação
- `regression_feature_importance.csv`: Importâncias para regressão

### Submissão Final
- `submission_final_two_stage.parquet`: **Arquivo principal para submissão**
- `submission_final_two_stage.csv`: Versão CSV para visualização
- `submission_detailed_two_stage.parquet`: Dados detalhados com probabilidades
- `final_pipeline_metadata.pkl`: Metadados completos do pipeline

## 🔧 Features Implementadas

### Categorias de Features
1. **Target de Classificação**: `vendeu` (1 se quantidade > 0)
2. **Features de Preço**: preço unitário, variações, médias temporais
3. **Features de Calendário**: componentes cíclicos, flags temporais
4. **Features de Hierarquia**: agregações por categoria, zipcode
5. **Features de Lag**: lags 1, 2, 3, 4 semanas
6. **Features Rolling**: médias móveis, desvio padrão, máximos
7. **Features de Tendência**: momentum, aceleração de vendas
8. **Features Hash**: embeddings para variáveis categóricas

### Principais Features
- `quantidade_lag_1`, `quantidade_lag_2`, `quantidade_lag_4`
- `quantidade_media_4w`, `quantidade_std_4w`
- `momentum_ratio`, `aceleracao`
- `preco_unitario`, `variacao_preco_sku_semanal`
- `mes_sin`, `mes_cos`, `eh_inicio_mes`
- `media_vendas_categoria_no_pdv`, `share_vendas_sku_na_categoria`

## 📈 Performance dos Modelos

### Validação Temporal
- **Treino**: Semanas 1-47 de 2022
- **Validação**: Últimas 5 semanas de 2022
- **Teste**: 5 semanas de Janeiro 2023

### Métricas (serão preenchidas após execução)
- **Classificador AUC**: [A ser calculado]
- **Classificador F1-Score**: [A ser calculado]
- **Regressor RMSE**: [A ser calculado]
- **Regressor R²**: [A ser calculado]

## 🚀 Como Usar

### 1. Executar Notebooks em Sequência
```bash
# Executar notebooks na ordem:
jupyter notebook 09-Data-Splitting-Time-Based.ipynb
jupyter notebook 10-Advanced-Feature-Engineering.ipynb
jupyter notebook 11-Classification-Model-Training.ipynb
jupyter notebook 12-Regression-Model-on-Sales-Training.ipynb
jupyter notebook 13-Final-Pipeline-Two-Stage.ipynb
```

### 2. Arquivo de Submissão
O arquivo principal para submissão é:
- `data/submissao3/submission_final_two_stage.parquet`

### 3. Formato da Submissão
```
semana | pdv_id | produto_id | quantity
-------|--------|------------|----------
2023-01-02 | 12345 | 67890 | 3
2023-01-02 | 12345 | 67891 | 0
...
```

## 🎯 Diferenciais desta Abordagem

1. **Validação Robusta**: Simula cenário real do desafio
2. **Dois Estágios**: Trata zeros separadamente da regressão
3. **Features Avançadas**: Captura padrões temporais e hierárquicos
4. **Pipeline Interpretável**: Cada etapa é clara e validável
5. **Threshold Otimizável**: Permite ajuste fino da decisão

## 📝 Observações

- Todos os notebooks preservam compatibilidade com dados existentes
- Features são criadas de forma consistente entre treino e teste
- Pipeline é reproduzível e versionado
- Metadados completos permitem auditoria e debugging

---

**Estratégia**: Modelo de Dois Estágios - Classificação + Regressão
**Objetivo**: Maximizar performance no desafio através de abordagem robusta e interpretável