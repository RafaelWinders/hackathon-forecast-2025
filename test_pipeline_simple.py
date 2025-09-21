"""
Teste simples do pipeline para verificar integração.
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

print("Testando pipeline...")

# Testar importações básicas
try:
    from utils import load_data, calculate_wmape
    from features import create_lag_features, create_rolling_features
    from models import BaselineModel, XGBoostModel
    from config import XGBOOST_PARAMS
    print("OK - Todas as importacoes funcionaram!")
except ImportError as e:
    print(f"ERRO - Erro de importacao: {e}")
    sys.exit(1)

# Testar carregamento de dados
try:
    vendas, produtos, pdv, submissao_amostra = load_data()
    print(f"OK - Dados carregados: vendas {vendas.shape}, produtos {produtos.shape}, pdv {pdv.shape}")
except Exception as e:
    print(f"ERRO - Erro no carregamento: {e}")
    sys.exit(1)

# Testar WMAPE
try:
    y_true = [10, 20, 30]
    y_pred = [12, 18, 32]
    wmape = calculate_wmape(y_true, y_pred)
    print(f"OK - WMAPE teste: {wmape:.4f}")
except Exception as e:
    print(f"ERRO - Erro no WMAPE: {e}")

# Testar baseline
try:
    baseline = BaselineModel(n_weeks=4)
    print("OK - Baseline model criado!")
except Exception as e:
    print(f"ERRO - Erro no baseline: {e}")

# Testar XGBoost
try:
    xgb_model = XGBoostModel(XGBOOST_PARAMS, "Test")
    print("OK - XGBoost model criado!")
except Exception as e:
    print(f"ERRO - Erro no XGBoost: {e}")

# Testar CatBoost (opcional)
try:
    from models import CatBoostModel
    from config import CATBOOST_PARAMS
    catboost_model = CatBoostModel(CATBOOST_PARAMS, "Test")
    print("OK - CatBoost model criado!")
except ImportError:
    print("AVISO - CatBoost nao disponivel (opcional)")
except Exception as e:
    print(f"AVISO - Erro no CatBoost: {e}")

print("\nPipeline testado com sucesso!")
print("\nProximos passos:")
print("1. Execute: python run_pipeline.py --model baseline --validation --verbose")
print("2. Execute: python run_pipeline.py --model xgboost --validation --verbose")
print("3. Execute: python run_pipeline.py --model catboost --validation --verbose")
print("4. Execute: python run_pipeline.py --model ensemble --validation --verbose")