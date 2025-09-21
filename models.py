"""
Wrappers para modelos de machine learning com interface padronizada.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import lightgbm as lgb
import xgboost as xgb
try:
    import catboost as cb
except ImportError:
    print("CatBoost não está instalado. Para usar CatBoost: pip install catboost")
    cb = None

from utils import calculate_wmape, print_validation_metrics
from config import RANDOM_SEED


class BaselineModel:
    """Modelo baseline usando média das últimas semanas."""

    def __init__(self, n_weeks=4):
        self.n_weeks = n_weeks
        self.name = f"Baseline-{n_weeks}weeks"

    def fit(self, X_train, y_train):
        """Baseline não precisa treinar."""
        self.train_data = X_train.copy()
        self.train_target = y_train.copy()
        return self

    def predict(self, X_test):
        """Predição baseada em média histórica."""
        predictions = []

        for idx, row in X_test.iterrows():
            # Filtrar histórico para o mesmo PDV/produto
            mask = (
                (self.train_data['pdv_id'] == row['pdv_id']) &
                (self.train_data['produto_id'] == row['produto_id'])
            )

            hist_target = self.train_target[mask]

            if len(hist_target) >= self.n_weeks:
                pred = hist_target.tail(self.n_weeks).mean()
            elif len(hist_target) > 0:
                pred = hist_target.mean()
            else:
                pred = 0

            predictions.append(max(0, pred))

        return np.array(predictions)


class LightGBMModel:
    """Wrapper para LightGBM."""

    def __init__(self, params=None, name="LightGBM"):
        self.params = params or {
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
        self.model = None
        self.name = name

    def fit(self, X_train, y_train, X_val=None, y_val=None, feature_names=None):
        """Treina o modelo LightGBM."""
        # Selecionar features se especificado
        if feature_names:
            X_train = X_train[feature_names]
            if X_val is not None:
                X_val = X_val[feature_names]

        # Dataset de treino
        train_data = lgb.Dataset(X_train, label=y_train)

        # Dataset de validação se fornecido
        valid_sets = [train_data]
        if X_val is not None and y_val is not None:
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            valid_sets.append(val_data)

        # Treinar modelo
        self.model = lgb.train(
            self.params,
            train_data,
            valid_sets=valid_sets,
            num_boost_round=1000,
            callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)]
        )

        return self

    def predict(self, X_test, feature_names=None):
        """Faz predições."""
        if feature_names:
            X_test = X_test[feature_names]
        return self.model.predict(X_test, num_iteration=self.model.best_iteration)

    def get_feature_importance(self, feature_names=None):
        """Retorna importância das features."""
        importance = self.model.feature_importance(importance_type='gain')
        if feature_names:
            return pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
        return importance


class XGBoostModel:
    """Wrapper para XGBoost."""

    def __init__(self, params=None, name="XGBoost"):
        self.params = params or {
            'objective': 'reg:squarederror',
            'eval_metric': 'mae',
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': RANDOM_SEED,
            'n_jobs': -1
        }
        self.model = None
        self.name = name

    def fit(self, X_train, y_train, X_val=None, y_val=None, feature_names=None):
        """Treina o modelo XGBoost."""
        # Selecionar features se especificado
        if feature_names:
            X_train = X_train[feature_names]
            if X_val is not None:
                X_val = X_val[feature_names]

        # Configurar early stopping
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))

        # Treinar modelo
        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            early_stopping_rounds=100,
            verbose=False
        )

        return self

    def predict(self, X_test, feature_names=None):
        """Faz predições."""
        if feature_names:
            X_test = X_test[feature_names]
        return self.model.predict(X_test)

    def get_feature_importance(self, feature_names=None):
        """Retorna importância das features."""
        importance = self.model.feature_importances_
        if feature_names:
            return pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
        return importance


class CatBoostModel:
    """Wrapper para CatBoost."""

    def __init__(self, params=None, name="CatBoost"):
        if cb is None:
            raise ImportError("CatBoost não está instalado")

        self.params = params or {
            'objective': 'MAE',
            'depth': 6,
            'learning_rate': 0.1,
            'iterations': 1000,
            'random_seed': RANDOM_SEED,
            'verbose': False
        }
        self.model = None
        self.name = name

    def fit(self, X_train, y_train, X_val=None, y_val=None, feature_names=None, cat_features=None):
        """Treina o modelo CatBoost."""
        # Selecionar features se especificado
        if feature_names:
            X_train = X_train[feature_names]
            if X_val is not None:
                X_val = X_val[feature_names]

        # Treinar modelo
        self.model = cb.CatBoostRegressor(**self.params)

        # Configurar validação
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = (X_val, y_val)

        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            cat_features=cat_features,
            early_stopping_rounds=100,
            verbose=False
        )

        return self

    def predict(self, X_test, feature_names=None):
        """Faz predições."""
        if feature_names:
            X_test = X_test[feature_names]
        return self.model.predict(X_test)

    def get_feature_importance(self, feature_names=None):
        """Retorna importância das features."""
        importance = self.model.feature_importances_
        if feature_names:
            return pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
        return importance


class TwoStageModel:
    """Modelo de dois estágios: Classificação + Regressão."""

    def __init__(self, classifier_params=None, regressor_params=None, threshold=0.5):
        # Classificador (LightGBM)
        clf_params = classifier_params or {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.1,
            'feature_fraction': 0.8,
            'verbose': -1,
            'random_state': RANDOM_SEED
        }

        # Regressor (LightGBM)
        reg_params = regressor_params or {
            'objective': 'regression',
            'metric': 'mae',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.1,
            'feature_fraction': 0.8,
            'verbose': -1,
            'random_state': RANDOM_SEED
        }

        self.classifier = LightGBMModel(clf_params, "Classifier")
        self.regressor = LightGBMModel(reg_params, "Regressor")
        self.threshold = threshold
        self.name = "TwoStage-LightGBM"

    def fit(self, X_train, y_train, X_val=None, y_val=None,
            clf_features=None, reg_features=None):
        """Treina ambos os modelos."""
        # Criar targets binários para classificação
        y_binary = (y_train > self.threshold).astype(int)
        y_val_binary = None
        if y_val is not None:
            y_val_binary = (y_val > self.threshold).astype(int)

        print("Treinando classificador...")
        self.classifier.fit(X_train, y_binary, X_val, y_val_binary, clf_features)

        # Filtrar apenas casos positivos para regressão
        positive_mask = y_train > self.threshold
        X_train_pos = X_train[positive_mask]
        y_train_pos = y_train[positive_mask]

        X_val_pos, y_val_pos = None, None
        if X_val is not None and y_val is not None:
            val_positive_mask = y_val > self.threshold
            X_val_pos = X_val[val_positive_mask]
            y_val_pos = y_val[val_positive_mask]

        print("Treinando regressor...")
        self.regressor.fit(X_train_pos, y_train_pos, X_val_pos, y_val_pos, reg_features)

        return self

    def predict(self, X_test, clf_features=None, reg_features=None):
        """Faz predições usando os dois estágios."""
        # Predições de classificação
        clf_probs = self.classifier.predict(X_test, clf_features)

        # Predições de regressão
        reg_preds = self.regressor.predict(X_test, reg_features)

        # Combinar predições
        final_preds = clf_probs * reg_preds

        return final_preds


def evaluate_model(model, X_test, y_test, feature_names=None):
    """Avalia modelo e retorna métricas."""
    predictions = model.predict(X_test, feature_names)
    predictions = np.maximum(0, predictions)  # Garantir não-negatividade

    metrics = print_validation_metrics(y_test, predictions, model.name)
    return predictions, metrics