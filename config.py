"""
Configurações centralizadas para o projeto de forecast de vendas.
"""

import os
from pathlib import Path

# Diretórios
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
SUBMISSIONS_DIR = BASE_DIR / "submissions"

# Arquivos de dados
VENDAS_FILE = DATA_DIR / "vendas_treino.csv"
PRODUTOS_FILE = DATA_DIR / "produtos.csv"
PDV_FILE = DATA_DIR / "pdv.csv"
SUBM_TEMPLATE = DATA_DIR / "submissao_amostra.csv"

# Configurações do modelo
RANDOM_SEED = 42
TEST_SIZE = 0.2
VALIDATION_WEEKS = 4

# Hiperparâmetros padrão
LGBM_PARAMS = {
    'objective': 'regression',
    'metric': 'mae',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.1,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'random_state': RANDOM_SEED
}

XGBOOST_PARAMS = {
    'objective': 'reg:squarederror',
    'eval_metric': 'mae',
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_SEED,
    'n_jobs': -1
}

CATBOOST_PARAMS = {
    'objective': 'MAE',
    'depth': 6,
    'learning_rate': 0.1,
    'iterations': 1000,
    'random_seed': RANDOM_SEED,
    'verbose': False
}

# Features para diferentes tipos de modelo
CLASSIFICATION_FEATURES = [
    'quantidade_lag_1', 'quantidade_lag_2', 'quantidade_lag_3', 'quantidade_lag_4',
    'preco_lag_1', 'preco_lag_2',
    'rolling_mean_4', 'rolling_std_4', 'rolling_mean_8',
    'ewm_alpha02', 'ewm_alpha05',
    'mes', 'dia_semana', 'semana_ano',
    'produto_categoria_encoded', 'pdv_regiao_encoded',
    'is_promocao', 'variacao_preco_pct'
]

REGRESSION_FEATURES = [
    'quantidade_lag_1', 'quantidade_lag_2', 'quantidade_lag_3', 'quantidade_lag_4',
    'preco_lag_1', 'preco_lag_2',
    'rolling_mean_4', 'rolling_std_4', 'rolling_mean_8', 'rolling_max_4',
    'ewm_alpha02', 'ewm_alpha05',
    'mes', 'dia_semana', 'semana_ano',
    'produto_categoria_encoded', 'pdv_regiao_encoded',
    'is_promocao', 'variacao_preco_pct',
    'trend_4weeks', 'cv_4weeks', 'momentum_2weeks'
]

# Configurações para validação temporal
TRAIN_START_DATE = '2022-01-01'
TRAIN_END_DATE = '2022-12-31'
VALIDATION_START_DATE = '2023-01-01'
VALIDATION_END_DATE = '2023-01-31'

# Configurações para submissão
SUBMISSION_COLUMNS = ['id', 'quantidade']
WMAPE_THRESHOLD = 0.15  # Threshold padrão para classificação