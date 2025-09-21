# Pipeline de Forecast de Vendas - Guia de Uso

## Visão Geral

Este pipeline modular foi desenvolvido para o hackathon de forecast de vendas, implementando múltiplos algoritmos de machine learning com engenharia de features avançada e validação temporal rigorosa.

## Estrutura do Projeto

```
hackathon-forecast-2025/
├── config.py              # Configurações centralizadas
├── utils.py               # Funções utilitárias
├── features.py            # Engenharia de features
├── models.py              # Wrappers para modelos
├── run_pipeline.py        # Script principal
├── notebooks/             # Notebooks para experimentação
│   ├── baseline_test.ipynb
│   ├── xgboost_test.ipynb
│   └── catboost_test.ipynb
└── submissions/           # Submissões geradas
```

## Instalação e Configuração

### Dependências

```bash
pip install pandas numpy scikit-learn lightgbm xgboost catboost matplotlib
```

### Verificação do Ambiente

```bash
python test_env.py
```

## Uso do Pipeline

### Comando Básico

```bash
python run_pipeline.py --model xgboost --output submissions/xgboost_final.csv
```

### Opções Disponíveis

#### Modelos
- `baseline`: Média das últimas 4 semanas
- `xgboost`: XGBoost com features otimizadas
- `catboost`: CatBoost com features categóricas nativas
- `ensemble`: Ensemble de XGBoost + LightGBM

#### Parâmetros
- `--validation`: Executa validação temporal antes da submissão
- `--optimize`: Executa otimização de hiperparâmetros
- `--verbose`: Modo verboso com logs detalhados

### Exemplos de Uso

#### 1. Baseline Simples
```bash
python run_pipeline.py --model baseline --output submissions/baseline.csv --verbose
```

#### 2. XGBoost com Validação
```bash
python run_pipeline.py --model xgboost --validation --output submissions/xgboost_validated.csv --verbose
```

#### 3. CatBoost Otimizado
```bash
python run_pipeline.py --model catboost --optimize --validation --output submissions/catboost_optimized.csv --verbose
```

#### 4. Ensemble Final
```bash
python run_pipeline.py --model ensemble --validation --output submissions/ensemble_final.csv --verbose
```

## Notebooks de Experimentação

### 1. Baseline Test (`notebooks/baseline_test.ipynb`)
- Implementa e testa o modelo baseline
- Compara diferentes janelas temporais (2, 4, 6, 8 semanas)
- Análise detalhada das predições

### 2. XGBoost Test (`notebooks/xgboost_test.ipynb`)
- Testa XGBoost simples vs dois estágios
- Otimização de hiperparâmetros
- Análise de feature importance
- Comparação com baseline

### 3. CatBoost Test (`notebooks/catboost_test.ipynb`)
- Implementa CatBoost com features categóricas nativas
- Otimização específica para WMAPE
- Grid search de hiperparâmetros
- Comparação com outros modelos

## Validação Temporal

O pipeline utiliza validação temporal rigorosa:
- **Período de Treino**: 2022-01-01 a 2022-11-30
- **Período de Validação**: 2022-12-01 a 2022-12-31
- **Período de Teste**: Janeiro 2023 (submissão)

### Métricas de Avaliação
- **WMAPE**: Weighted Mean Absolute Percentage Error (métrica principal)
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Squared Error

## Engenharia de Features

### Features Implementadas

#### 1. Features de Lag
- `quantidade_lag_1` a `quantidade_lag_4`: Lags de quantidade
- `preco_lag_1`, `preco_lag_2`: Lags de preço

#### 2. Features de Rolling Window
- `rolling_mean_4`, `rolling_mean_8`: Médias móveis
- `rolling_std_4`: Desvio padrão móvel
- `rolling_max_4`: Máximo móvel

#### 3. Features de Tendência
- `trend_4weeks`: Tendência linear 4 semanas
- `momentum_2weeks`: Momentum 2 semanas
- `cv_4weeks`: Coeficiente de variação

#### 4. Features de Preço
- `variacao_preco_pct`: Variação percentual do preço
- `is_promocao`: Indicador de promoção

#### 5. Features Temporais
- `mes`, `dia_semana`, `semana_ano`: Features calendárias
- `produto_categoria_encoded`: Categoria do produto
- `pdv_regiao_encoded`: Região do PDV

### Prevenção de Data Leakage

Todas as features são calculadas usando apenas dados do passado:
- Rolling features baseadas em `quantidade_lag_1`
- Tendências calculadas com janelas históricas
- Features de preço usam valores defasados

## Modelos Implementados

### 1. Baseline
- **Algoritmo**: Média simples das últimas N semanas
- **Vantagem**: Robusto, sem overfitting
- **WMAPE Esperado**: 0.3-0.5

### 2. XGBoost
- **Configuração**: Regressão direta
- **Features**: Todas as numéricas + categóricas encodadas
- **Otimização**: Grid search em depth, learning_rate, subsample

### 3. CatBoost
- **Vantagem**: Lida nativamente com categóricas
- **Features**: Numéricas + categóricas nativas
- **Otimização**: Depth, learning_rate, l2_leaf_reg

### 4. Ensemble
- **Composição**: XGBoost + LightGBM
- **Método**: Média simples das predições
- **Vantagem**: Reduz overfitting

## Resultados Esperados

### Performance Típica (WMAPE)
- **Baseline**: ~0.40
- **XGBoost**: ~0.25-0.30
- **CatBoost**: ~0.25-0.30
- **Ensemble**: ~0.23-0.28

### Melhoria sobre Baseline
- **XGBoost**: 20-35% de melhoria
- **CatBoost**: 20-35% de melhoria
- **Ensemble**: 30-40% de melhoria

## Arquivos de Submissão

### Formato
```csv
id,quantidade
1_1_1,12.5
1_1_2,8.3
...
```

### Validação
- IDs seguem formato: `pdv_produto_semana`
- Quantidades são não-negativas
- Total de 4 semanas de Janeiro 2023

## Troubleshooting

### Erro: CatBoost não encontrado
```bash
pip install catboost
```

### Erro: Features não encontradas
Verifique se todas as features foram aplicadas corretamente nos dados.

### Erro: Memória insuficiente
Reduza o número de iterações nos parâmetros dos modelos.

### Performance ruim
1. Verifique data leakage nas features
2. Ajuste período de validação
3. Otimize hiperparâmetros

## Logs e Experimentos

O pipeline gera automaticamente:
- `experiments.log`: Log de todos os experimentos
- Métricas de validação detalhadas
- Informações sobre features utilizadas

## Próximos Passos

Para melhorar ainda mais a performance:

1. **Feature Engineering Avançada**
   - Features de interação
   - Agregações por categoria/região
   - Features sazonais

2. **Modelos Avançados**
   - Neural Networks
   - AutoML (AutoGluon, H2O)
   - Stacking de modelos

3. **Validação Robusta**
   - Validação cruzada temporal
   - Multiple time series splits
   - Backtesting extenso

4. **Otimização**
   - Bayesian optimization
   - Optuna para hiperparâmetros
   - Feature selection automática