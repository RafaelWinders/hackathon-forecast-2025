"""
Pipeline Otimizado para Redução de WMAPE
Versão 5.0 - Abordagem Simplificada
Meta: WMAPE < 60%
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

class OptimizedPipeline:
    """
    Pipeline simplificado focado em reduzir WMAPE.
    Mudanças principais:
    - Modelo único (sem 2 estágios)
    - Zero-inflated regression
    - Calibração agressiva
    - Features otimizadas para WMAPE
    """

    def __init__(self, model_type='lgbm'):
        self.model_type = model_type
        self.model = None
        self.calibration_factor = 5.0  # Calibração agressiva
        self.min_prediction = 1.0
        self.feature_importance = None

    def create_wmape_features(self, df):
        """
        Cria features específicas para reduzir WMAPE.
        Foco em capturar padrões de alto volume.
        """
        df = df.copy()

        # 1. Features de volume histórico (críticas para WMAPE)
        if 'quantidade_lag_1' in df.columns:
            # Indicador de produto de alto volume
            df['is_high_volume'] = (df['quantidade_lag_1'] > df['quantidade_lag_1'].quantile(0.75)).astype(int)

            # Volume acumulado últimas 4 semanas
            df['volume_accumulated_4w'] = (
                df['quantidade_lag_1'].fillna(0) +
                df['quantidade_lag_2'].fillna(0) +
                df['quantidade_lag_3'].fillna(0) +
                df['quantidade_lag_4'].fillna(0)
            )

            # Taxa de crescimento
            df['growth_rate'] = np.where(
                df['quantidade_lag_2'] > 0,
                (df['quantidade_lag_1'] - df['quantidade_lag_2']) / df['quantidade_lag_2'],
                0
            )
            df['growth_rate'] = df['growth_rate'].clip(-2, 2)

        # 2. Features de pico (capturar vendas altas)
        if 'quantidade_max_4w' in df.columns:
            df['is_peak_period'] = (df['quantidade_lag_1'] == df['quantidade_max_4w']).astype(int)
            df['peak_ratio'] = df['quantidade_lag_1'] / (df['quantidade_max_4w'] + 1)

        # 3. Features de sazonalidade forte
        if 'mes' in df.columns:
            # Meses de alta venda
            high_sales_months = [11, 12, 1]  # Nov, Dez, Jan
            df['is_high_season'] = df['mes'].isin(high_sales_months).astype(int)

            # Início/fim de mês (pagamento)
            if 'dia_do_mes' in df.columns:
                df['is_payment_period'] = ((df['dia_do_mes'] <= 5) | (df['dia_do_mes'] >= 25)).astype(int)

        # 4. Features de intermitência melhorada
        if 'semanas_sem_venda_consecutivas_lag_1' in df.columns:
            # Produto voltando de pausa
            df['returning_product'] = (
                (df['semanas_sem_venda_consecutivas_lag_1'] > 2) &
                (df['quantidade_lag_1'] > 0)
            ).astype(int)

            # Produto regular vs intermitente
            df['is_regular'] = (df['semanas_sem_venda_consecutivas_lag_1'] == 0).astype(int)

        # 5. Features de contexto econômico
        if 'preco_lag_1' in df.columns and 'preco_lag_2' in df.columns:
            # Desconto ativo
            df['has_discount'] = (df['preco_lag_1'] < df['preco_lag_2'] * 0.95).astype(int)

            # Variação de preço
            df['price_change'] = np.abs(df['preco_lag_1'] - df['preco_lag_2']) / (df['preco_lag_2'] + 1)

        # 6. Interações importantes para WMAPE
        if 'is_high_volume' in df.columns and 'is_high_season' in df.columns:
            df['high_volume_high_season'] = df['is_high_volume'] * df['is_high_season']

        if 'has_discount' in df.columns and 'is_payment_period' in df.columns:
            df['discount_payment_period'] = df['has_discount'] * df['is_payment_period']

        return df

    def prepare_features(self, df):
        """
        Prepara features finais para o modelo.
        """
        # Criar features WMAPE
        df = self.create_wmape_features(df)

        # Selecionar features numéricas
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        # Remover colunas problemáticas
        exclude_cols = ['quantidade', 'faturamento', 'vendeu', 'semana', 'index']
        feature_cols = [col for col in numeric_cols if col not in exclude_cols]

        # Garantir que não há NaN ou infinitos
        X = df[feature_cols].fillna(0)
        X = X.replace([np.inf, -np.inf], 0)

        return X, feature_cols

    def train_lgbm(self, X_train, y_train, X_val, y_val):
        """
        Treina modelo LightGBM otimizado para WMAPE.
        """
        # Calcular pesos baseados no impacto no WMAPE
        weights = np.sqrt(y_train + 1)  # Peso maior para valores altos

        # Parâmetros anti-overfitting e WMAPE-focused
        params = {
            'objective': 'tweedie',  # Melhor para dados com zeros
            'tweedie_variance_power': 1.5,  # Entre Poisson (1) e Gamma (2)
            'metric': 'mae',
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'seed': 42,

            # Anti-overfitting forte
            'num_leaves': 31,  # Reduzido de 100
            'max_depth': 5,    # Reduzido de 8
            'learning_rate': 0.03,  # Reduzido

            # Regularização forte
            'lambda_l1': 10.0,
            'lambda_l2': 10.0,
            'min_child_samples': 2000,  # Aumentado
            'min_data_in_leaf': 2000,   # Aumentado

            # Subsampling
            'feature_fraction': 0.6,
            'bagging_fraction': 0.6,
            'bagging_freq': 1,
        }

        # Datasets
        train_data = lgb.Dataset(X_train, label=y_train, weight=weights)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        # Treinar
        model = lgb.train(
            params,
            train_data,
            valid_sets=[val_data],
            num_boost_round=500,
            callbacks=[
                lgb.early_stopping(50, verbose=False),
                lgb.log_evaluation(100)
            ]
        )

        self.model = model
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importance(importance_type='gain')
        }).sort_values('importance', ascending=False)

        return model

    def train_xgboost(self, X_train, y_train, X_val, y_val):
        """
        Treina modelo XGBoost como alternativa.
        """
        # Pesos para WMAPE
        weights = np.sqrt(y_train + 1)

        # Parâmetros XGBoost otimizados
        params = {
            'objective': 'count:poisson',  # Para dados de contagem
            'eval_metric': 'mae',
            'seed': 42,

            # Anti-overfitting
            'max_depth': 4,
            'learning_rate': 0.03,
            'n_estimators': 500,

            # Regularização
            'reg_alpha': 10.0,   # L1
            'reg_lambda': 10.0,  # L2
            'min_child_weight': 100,

            # Subsampling
            'subsample': 0.6,
            'colsample_bytree': 0.6,

            'verbosity': 1
        }

        model = xgb.XGBRegressor(**params)

        # Treinar com early stopping
        model.fit(
            X_train, y_train,
            sample_weight=weights,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=50,
            verbose=100
        )

        self.model = model

        # Feature importance
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        return model

    def post_process_predictions(self, predictions, X=None):
        """
        Post-processamento agressivo para corrigir WMAPE.
        """
        # 1. Aplicar transformação inversa se necessário
        predictions = np.maximum(predictions, 0)

        # 2. Calibração agressiva (5.0x)
        predictions = predictions * self.calibration_factor

        # 3. Boost adicional para produtos de alto volume
        if X is not None and 'is_high_volume' in X.columns:
            high_volume_mask = X['is_high_volume'] == 1
            predictions[high_volume_mask] = predictions[high_volume_mask] * 1.2

        # 4. Boost sazonal
        if X is not None and 'is_high_season' in X.columns:
            high_season_mask = X['is_high_season'] == 1
            predictions[high_season_mask] = predictions[high_season_mask] * 1.1

        # 5. Garantir mínimo
        predictions = np.maximum(predictions, self.min_prediction)

        # 6. Arredondar para inteiros
        predictions = np.round(predictions).astype(int)

        return predictions

    def fit(self, train_df, val_df):
        """
        Treina o pipeline completo.
        """
        print('🚀 Treinando Pipeline Otimizado...')

        # Preparar features
        X_train, feature_cols = self.prepare_features(train_df)
        X_val, _ = self.prepare_features(val_df)

        # Garantir que validação tem as mesmas features
        X_val = X_val[feature_cols]

        # Target
        y_train = train_df['quantidade'].values
        y_val = val_df['quantidade'].values

        print(f'📊 Features: {len(feature_cols)}')
        print(f'📊 Treino: {X_train.shape}')
        print(f'📊 Validação: {X_val.shape}')

        # Treinar modelo
        if self.model_type == 'lgbm':
            print('🌲 Treinando LightGBM...')
            self.train_lgbm(X_train, y_train, X_val, y_val)
        else:
            print('🚀 Treinando XGBoost...')
            self.train_xgboost(X_train, y_train, X_val, y_val)

        # Avaliar
        train_pred = self.predict(train_df, apply_post_process=False)
        val_pred = self.predict(val_df, apply_post_process=False)

        train_mae = mean_absolute_error(y_train, train_pred)
        val_mae = mean_absolute_error(y_val, val_pred)

        print(f'\n📊 Performance (sem post-processing):')
        print(f'   MAE Treino: {train_mae:.3f}')
        print(f'   MAE Validação: {val_mae:.3f}')
        print(f'   Overfitting: {((val_mae - train_mae) / train_mae * 100):.1f}%')

        # Com post-processing
        val_pred_post = self.post_process_predictions(val_pred, X_val)
        wmape = self.calculate_wmape(y_val, val_pred_post)

        print(f'\n📊 Performance (com post-processing):')
        print(f'   WMAPE: {wmape:.1f}%')
        print(f'   Calibração aplicada: {self.calibration_factor}x')

        return self

    def predict(self, df, apply_post_process=True):
        """
        Faz predições no dataframe.
        """
        X, feature_cols = self.prepare_features(df)

        # Garantir mesmas features do treino
        if hasattr(self, 'feature_cols_'):
            X = X[self.feature_cols_]

        # Predizer
        if self.model_type == 'lgbm':
            predictions = self.model.predict(X, num_iteration=self.model.best_iteration)
        else:
            predictions = self.model.predict(X)

        # Post-processing
        if apply_post_process:
            predictions = self.post_process_predictions(predictions, X)

        return predictions

    @staticmethod
    def calculate_wmape(y_true, y_pred):
        """Calcula WMAPE."""
        return np.sum(np.abs(y_true - y_pred)) / np.sum(y_true) * 100 if np.sum(y_true) > 0 else 0

# Função principal para treinar e avaliar
def train_optimized_pipeline(train_path, val_path, model_type='lgbm'):
    """
    Treina o pipeline otimizado.
    """
    print('='*70)
    print('PIPELINE OTIMIZADO V5.0 - FOCO EM WMAPE')
    print('='*70)

    # Carregar dados
    print('\n📂 Carregando dados...')
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    print(f'   Treino: {train_df.shape}')
    print(f'   Validação: {val_df.shape}')

    # Criar e treinar pipeline
    pipeline = OptimizedPipeline(model_type=model_type)
    pipeline.fit(train_df, val_df)

    # Top features
    if pipeline.feature_importance is not None:
        print('\n📊 Top 10 Features:')
        for idx, row in pipeline.feature_importance.head(10).iterrows():
            print(f'   {row["feature"]:30s}: {row["importance"]:.1f}')

    return pipeline

if __name__ == "__main__":
    # Paths
    train_path = 'data/submissao3/train_features.parquet'
    val_path = 'data/submissao3/validation_features.parquet'

    # Treinar pipeline otimizado
    pipeline = train_optimized_pipeline(train_path, val_path, model_type='lgbm')

    # Salvar
    import pickle
    with open('data/submissao3/pipeline_optimized_v5.pkl', 'wb') as f:
        pickle.dump(pipeline, f)

    print('\n✅ Pipeline otimizado salvo!')