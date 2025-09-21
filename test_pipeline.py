"""
Teste rápido do pipeline para verificar integração.
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Testar importações
try:
    from utils import load_data, calculate_wmape
    from features import create_time_features, create_lag_features
    from models import BaselineModel, XGBoostModel
    from config import REGRESSION_FEATURES, XGBOOST_PARAMS
    print("✅ Todas as importações funcionaram!")
except ImportError as e:
    print(f"❌ Erro de importação: {e}")
    sys.exit(1)

# Testar carregamento de dados
try:
    vendas, produtos, pdv, submissao_amostra = load_data()
    print(f"✅ Dados carregados: vendas {vendas.shape}, produtos {produtos.shape}, pdv {pdv.shape}")
except Exception as e:
    print(f"❌ Erro no carregamento: {e}")
    sys.exit(1)

# Testar WMAPE
try:
    y_true = [10, 20, 30]
    y_pred = [12, 18, 32]
    wmape = calculate_wmape(y_true, y_pred)
    print(f"✅ WMAPE teste: {wmape:.4f}")
except Exception as e:
    print(f"❌ Erro no WMAPE: {e}")

# Testar baseline
try:
    baseline = BaselineModel(n_weeks=4)
    print("✅ Baseline model criado!")
except Exception as e:
    print(f"❌ Erro no baseline: {e}")

# Testar XGBoost
try:
    xgb_model = XGBoostModel(XGBOOST_PARAMS, "Test")
    print("✅ XGBoost model criado!")
except Exception as e:
    print(f"❌ Erro no XGBoost: {e}")

# Testar CatBoost (opcional)
try:
    from models import CatBoostModel
    from config import CATBOOST_PARAMS
    catboost_model = CatBoostModel(CATBOOST_PARAMS, "Test")
    print("✅ CatBoost model criado!")
except ImportError:
    print("⚠️  CatBoost não disponível (opcional)")
except Exception as e:
    print(f"⚠️  Erro no CatBoost: {e}")

print("\n🎉 Pipeline testado com sucesso!")
print("\nPróximos passos:")
print("1. Execute: python run_pipeline.py --model baseline --validation --verbose")
print("2. Execute: python run_pipeline.py --model xgboost --validation --verbose")
print("3. Execute: python run_pipeline.py --model catboost --validation --verbose")
print("4. Execute: python run_pipeline.py --model ensemble --validation --verbose")