"""
Pipeline completo para o Hackathon de Forecast de Vendas.

Este script executa todo o pipeline de ML:
1. Carregamento dos dados
2. Aplicação de features
3. Treinamento de modelos
4. Geração de submissão

Uso:
    python run_pipeline.py --model [baseline|xgboost|catboost|ensemble] --output submissions/final.csv
"""

import argparse
import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Importar módulos locais
from utils import *
from features import *
from models import *
from config import *


def parse_arguments():
    """Parse argumentos da linha de comando."""
    parser = argparse.ArgumentParser(description='Pipeline de Forecast de Vendas')

    parser.add_argument(
        '--model',
        type=str,
        choices=['baseline', 'xgboost', 'catboost', 'ensemble'],
        default='xgboost',
        help='Modelo a ser usado'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='submissions/pipeline_submission.csv',
        help='Arquivo de saída da submissão'
    )

    parser.add_argument(
        '--validation',
        action='store_true',
        help='Executar validação temporal'
    )

    parser.add_argument(
        '--optimize',
        action='store_true',
        help='Executar otimização de hiperparâmetros'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Modo verboso'
    )

    return parser.parse_args()


def load_and_prepare_data(verbose=False):
    """Carrega e prepara todos os dados."""
    if verbose:
        print("="*50)
        print("CARREGAMENTO DOS DADOS")
        print("="*50)

    # Carregar dados
    vendas, produtos, pdv, submissao_amostra = load_data()

    # Preparar dados base
    df = prepare_base_data(vendas, produtos, pdv)

    if verbose:
        print(f"Dados preparados: {df.shape}")
        print(f"Período: {df['data'].min()} a {df['data'].max()}")

    return df, submissao_amostra


def apply_features(df, verbose=False):
    """Aplica todas as features de engenharia."""
    if verbose:
        print("\n" + "="*50)
        print("ENGENHARIA DE FEATURES")
        print("="*50)

    # Features temporais e categóricas
    df = create_time_features(df)
    df = encode_categorical_features(df)

    # Features de engenharia
    df = create_lag_features(df)
    df = create_rolling_features(df)
    df = create_price_features(df)
    df = create_trend_features(df)
    df = create_categorical_aggregations(df)

    if verbose:
        print(f"Features aplicadas. Shape final: {df.shape}")
        print(f"Total de colunas: {len(df.columns)}")

    return df


def run_validation(df, model_type, optimize=False, verbose=False):
    """Executa validação temporal."""
    if verbose:
        print("\n" + "="*50)
        print("VALIDAÇÃO TEMPORAL")
        print("="*50)

    # Split temporal
    train_df, val_df = create_validation_split(df, validation_weeks=4)

    # Remover NaN
    train_df = train_df.dropna().reset_index(drop=True)
    val_df = val_df.dropna().reset_index(drop=True)

    if verbose:
        print(f"Treino: {train_df.shape}")
        print(f"Validação: {val_df.shape}")

    # Preparar dados
    if model_type == 'baseline':
        X_train = train_df[['pdv_id', 'produto_id', 'data']].copy()
        X_val = val_df[['pdv_id', 'produto_id', 'data']].copy()
    else:
        X_train = train_df[REGRESSION_FEATURES].copy()
        X_val = val_df[REGRESSION_FEATURES].copy()

    y_train = train_df['quantidade'].copy()
    y_val = val_df['quantidade'].copy()

    # Treinar e avaliar modelos
    results = {}

    # Baseline
    if verbose:
        print("\nTestando Baseline...")
    baseline = BaselineModel(n_weeks=4)
    baseline_X_train = train_df[['pdv_id', 'produto_id', 'data']].copy()
    baseline_X_val = val_df[['pdv_id', 'produto_id', 'data']].copy()

    baseline.fit(baseline_X_train, y_train)
    baseline_preds = baseline.predict(baseline_X_val)
    baseline_metrics = print_validation_metrics(y_val, baseline_preds, "Baseline")
    results['baseline'] = baseline_metrics

    # Modelo solicitado
    if model_type != 'baseline':
        if verbose:
            print(f"\nTestando {model_type.upper()}...")

        if model_type == 'xgboost':
            if optimize:
                # Grid search simples
                best_params = optimize_xgboost(X_train, y_train, X_val, y_val, verbose)
                model = XGBoostModel(best_params, "XGBoost-Optimized")
            else:
                model = XGBoostModel(XGBOOST_PARAMS, "XGBoost")

            model.fit(X_train, y_train, X_val, y_val, REGRESSION_FEATURES)
            predictions = model.predict(X_val, REGRESSION_FEATURES)

        elif model_type == 'catboost':
            try:
                # Preparar features categóricas para CatBoost
                train_df_cat = prepare_catboost_features(train_df)
                val_df_cat = prepare_catboost_features(val_df)

                X_train_cat = train_df_cat[get_catboost_features()]
                X_val_cat = val_df_cat[get_catboost_features()]

                if optimize:
                    best_params = optimize_catboost(X_train_cat, y_train, X_val_cat, y_val, verbose)
                    model = CatBoostModel(best_params, "CatBoost-Optimized")
                else:
                    model = CatBoostModel(CATBOOST_PARAMS, "CatBoost")

                cat_indices = get_catboost_cat_indices()
                model.fit(X_train_cat, y_train, X_val_cat, y_val,
                         get_catboost_features(), cat_indices)
                predictions = model.predict(X_val_cat, get_catboost_features())

            except ImportError:
                print("CatBoost não disponível. Usando XGBoost como fallback.")
                model = XGBoostModel(XGBOOST_PARAMS, "XGBoost-Fallback")
                model.fit(X_train, y_train, X_val, y_val, REGRESSION_FEATURES)
                predictions = model.predict(X_val, REGRESSION_FEATURES)

        elif model_type == 'ensemble':
            predictions = run_ensemble_validation(X_train, y_train, X_val, y_val, verbose)

        predictions = np.maximum(0, predictions)
        model_metrics = print_validation_metrics(y_val, predictions, model_type.upper())
        results[model_type] = model_metrics

        # Comparação
        improvement = (baseline_metrics['wmape'] - model_metrics['wmape']) / baseline_metrics['wmape'] * 100
        if verbose:
            print(f"\nMelhoria sobre baseline: {improvement:.1f}%")

    return results


def optimize_xgboost(X_train, y_train, X_val, y_val, verbose=False):
    """Otimização simples de hiperparâmetros XGBoost."""
    if verbose:
        print("Otimizando XGBoost...")

    param_grid = {
        'max_depth': [4, 6, 8],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8, 0.9]
    }

    best_params = XGBOOST_PARAMS.copy()
    best_wmape = float('inf')

    for max_depth in param_grid['max_depth']:
        for lr in param_grid['learning_rate']:
            for subsample in param_grid['subsample']:
                params = XGBOOST_PARAMS.copy()
                params.update({
                    'max_depth': max_depth,
                    'learning_rate': lr,
                    'subsample': subsample
                })

                try:
                    model = XGBoostModel(params)
                    model.fit(X_train, y_train, X_val, y_val, REGRESSION_FEATURES)
                    preds = model.predict(X_val, REGRESSION_FEATURES)
                    preds = np.maximum(0, preds)

                    wmape = calculate_wmape(y_val, preds)

                    if wmape < best_wmape:
                        best_wmape = wmape
                        best_params = params.copy()

                    if verbose:
                        print(f"  {max_depth}-{lr}-{subsample}: WMAPE {wmape:.4f}")

                except Exception as e:
                    if verbose:
                        print(f"  Erro: {e}")

    if verbose:
        print(f"Melhor WMAPE: {best_wmape:.4f}")

    return best_params


def optimize_catboost(X_train, y_train, X_val, y_val, verbose=False):
    """Otimização simples de hiperparâmetros CatBoost."""
    if verbose:
        print("Otimizando CatBoost...")

    param_grid = {
        'depth': [4, 6, 8],
        'learning_rate': [0.03, 0.05, 0.1],
        'l2_leaf_reg': [1, 3, 5]
    }

    best_params = CATBOOST_PARAMS.copy()
    best_wmape = float('inf')

    for depth in param_grid['depth']:
        for lr in param_grid['learning_rate']:
            for l2_reg in param_grid['l2_leaf_reg']:
                params = CATBOOST_PARAMS.copy()
                params.update({
                    'depth': depth,
                    'learning_rate': lr,
                    'l2_leaf_reg': l2_reg,
                    'iterations': 500,
                    'verbose': False
                })

                try:
                    model = CatBoostModel(params)
                    cat_indices = get_catboost_cat_indices()
                    model.fit(X_train, y_train, X_val, y_val,
                             get_catboost_features(), cat_indices)
                    preds = model.predict(X_val, get_catboost_features())
                    preds = np.maximum(0, preds)

                    wmape = calculate_wmape(y_val, preds)

                    if wmape < best_wmape:
                        best_wmape = wmape
                        best_params = params.copy()

                    if verbose:
                        print(f"  {depth}-{lr}-{l2_reg}: WMAPE {wmape:.4f}")

                except Exception as e:
                    if verbose:
                        print(f"  Erro: {e}")

    if verbose:
        print(f"Melhor WMAPE: {best_wmape:.4f}")

    return best_params


def prepare_catboost_features(df):
    """Prepara features categóricas para CatBoost."""
    df = df.copy()
    df['categoria_cat'] = df['categoria'].fillna('Unknown').astype('category')
    df['regiao_cat'] = df['regiao'].fillna('Unknown').astype('category')
    df['mes_cat'] = df['mes'].astype('category')
    df['dia_semana_cat'] = df['dia_semana'].astype('category')
    return df


def get_catboost_features():
    """Retorna lista de features para CatBoost."""
    numeric_features = [
        'quantidade_lag_1', 'quantidade_lag_2', 'quantidade_lag_3', 'quantidade_lag_4',
        'preco_lag_1', 'preco_lag_2',
        'rolling_mean_4', 'rolling_std_4', 'rolling_mean_8', 'rolling_max_4',
        'ewm_alpha02', 'ewm_alpha05',
        'variacao_preco_pct', 'trend_4weeks', 'cv_4weeks', 'momentum_2weeks',
        'pdv_id', 'produto_id', 'ano', 'mes', 'dia', 'dia_semana', 'semana_ano'
    ]

    categorical_features = [
        'categoria_cat', 'regiao_cat', 'mes_cat', 'dia_semana_cat'
    ]

    return numeric_features + categorical_features


def get_catboost_cat_indices():
    """Retorna índices das features categóricas para CatBoost."""
    all_features = get_catboost_features()
    categorical_features = ['categoria_cat', 'regiao_cat', 'mes_cat', 'dia_semana_cat']
    return [all_features.index(cat) for cat in categorical_features]


def run_ensemble_validation(X_train, y_train, X_val, y_val, verbose=False):
    """Executa ensemble de modelos."""
    if verbose:
        print("Executando ensemble...")

    predictions = []

    # XGBoost
    xgb_model = XGBoostModel(XGBOOST_PARAMS, "XGBoost-Ensemble")
    xgb_model.fit(X_train, y_train, X_val, y_val, REGRESSION_FEATURES)
    xgb_preds = xgb_model.predict(X_val, REGRESSION_FEATURES)
    predictions.append(xgb_preds)

    # LightGBM
    lgb_model = LightGBMModel(LGBM_PARAMS, "LightGBM-Ensemble")
    lgb_model.fit(X_train, y_train, X_val, y_val, REGRESSION_FEATURES)
    lgb_preds = lgb_model.predict(X_val, REGRESSION_FEATURES)
    predictions.append(lgb_preds)

    # Ensemble (média simples)
    ensemble_preds = np.mean(predictions, axis=0)

    if verbose:
        print(f"Modelos no ensemble: {len(predictions)}")

    return ensemble_preds


def train_final_model_and_predict(df, submissao_amostra, model_type, optimize=False, verbose=False):
    """Treina modelo final e gera predições para submissão."""
    if verbose:
        print("\n" + "="*50)
        print("TREINAMENTO FINAL E SUBMISSÃO")
        print("="*50)

    # Preparar dados de submissão
    df_combined, df_subm = create_submission_data(df, submissao_amostra)

    # Aplicar features
    df_combined = apply_features(df_combined, verbose=False)

    # Separar treino e submissão
    train_full = df_combined[df_combined['quantidade'].notna()].dropna().reset_index(drop=True)
    subm_full = df_combined[df_combined['quantidade'].isna()].dropna().reset_index(drop=True)

    if verbose:
        print(f"Dados de treino: {train_full.shape}")
        print(f"Dados de submissão: {subm_full.shape}")

    # Treinar modelo final
    if model_type == 'baseline':
        X_full = train_full[['pdv_id', 'produto_id', 'data']].copy()
        y_full = train_full['quantidade'].copy()
        X_subm = subm_full[['pdv_id', 'produto_id', 'data']].copy()

        model = BaselineModel(n_weeks=4)
        model.fit(X_full, y_full)
        predictions = model.predict(X_subm)

    elif model_type == 'xgboost':
        X_full = train_full[REGRESSION_FEATURES].copy()
        y_full = train_full['quantidade'].copy()
        X_subm = subm_full[REGRESSION_FEATURES].copy()

        if optimize:
            # Re-otimizar se solicitado
            train_split, val_split = create_validation_split(train_full, validation_weeks=4)
            train_split = train_split.dropna().reset_index(drop=True)
            val_split = val_split.dropna().reset_index(drop=True)

            X_opt_train = train_split[REGRESSION_FEATURES]
            y_opt_train = train_split['quantidade']
            X_opt_val = val_split[REGRESSION_FEATURES]
            y_opt_val = val_split['quantidade']

            best_params = optimize_xgboost(X_opt_train, y_opt_train, X_opt_val, y_opt_val, verbose)
            model = XGBoostModel(best_params, "XGBoost-Final")
        else:
            model = XGBoostModel(XGBOOST_PARAMS, "XGBoost-Final")

        model.fit(X_full, y_full, feature_names=REGRESSION_FEATURES)
        predictions = model.predict(X_subm, REGRESSION_FEATURES)

    elif model_type == 'catboost':
        try:
            # Preparar features categóricas
            train_full_cat = prepare_catboost_features(train_full)
            subm_full_cat = prepare_catboost_features(subm_full)

            X_full = train_full_cat[get_catboost_features()].copy()
            y_full = train_full_cat['quantidade'].copy()
            X_subm = subm_full_cat[get_catboost_features()].copy()

            if optimize:
                # Re-otimizar se solicitado
                train_split, val_split = create_validation_split(train_full_cat, validation_weeks=4)
                train_split = train_split.dropna().reset_index(drop=True)
                val_split = val_split.dropna().reset_index(drop=True)

                X_opt_train = train_split[get_catboost_features()]
                y_opt_train = train_split['quantidade']
                X_opt_val = val_split[get_catboost_features()]
                y_opt_val = val_split['quantidade']

                best_params = optimize_catboost(X_opt_train, y_opt_train, X_opt_val, y_opt_val, verbose)
                model = CatBoostModel(best_params, "CatBoost-Final")
            else:
                model = CatBoostModel(CATBOOST_PARAMS, "CatBoost-Final")

            cat_indices = get_catboost_cat_indices()
            model.fit(X_full, y_full, feature_names=get_catboost_features(), cat_features=cat_indices)
            predictions = model.predict(X_subm, get_catboost_features())

        except ImportError:
            if verbose:
                print("CatBoost não disponível. Usando XGBoost como fallback.")
            return train_final_model_and_predict(df, submissao_amostra, 'xgboost', optimize, verbose)

    elif model_type == 'ensemble':
        X_full = train_full[REGRESSION_FEATURES].copy()
        y_full = train_full['quantidade'].copy()
        X_subm = subm_full[REGRESSION_FEATURES].copy()

        ensemble_preds = []

        # XGBoost
        xgb_model = XGBoostModel(XGBOOST_PARAMS, "XGBoost-Ensemble-Final")
        xgb_model.fit(X_full, y_full, feature_names=REGRESSION_FEATURES)
        xgb_preds = xgb_model.predict(X_subm, REGRESSION_FEATURES)
        ensemble_preds.append(xgb_preds)

        # LightGBM
        lgb_model = LightGBMModel(LGBM_PARAMS, "LightGBM-Ensemble-Final")
        lgb_model.fit(X_full, y_full, feature_names=REGRESSION_FEATURES)
        lgb_preds = lgb_model.predict(X_subm, REGRESSION_FEATURES)
        ensemble_preds.append(lgb_preds)

        # Média
        predictions = np.mean(ensemble_preds, axis=0)

        if verbose:
            print(f"Ensemble de {len(ensemble_preds)} modelos")

    # Garantir não-negatividade
    predictions = np.maximum(0, predictions)

    if verbose:
        print(f"Predições geradas:")
        print(f"  Min: {predictions.min():.2f}")
        print(f"  Max: {predictions.max():.2f}")
        print(f"  Média: {predictions.mean():.2f}")
        print(f"  Zeros: {(predictions == 0).sum()}/{len(predictions)}")

    return predictions, submissao_amostra['id']


def main():
    """Função principal."""
    args = parse_arguments()

    if args.verbose:
        print("PIPELINE DE FORECAST DE VENDAS")
        print("="*50)
        print(f"Modelo: {args.model}")
        print(f"Arquivo de saída: {args.output}")
        print(f"Validação: {args.validation}")
        print(f"Otimização: {args.optimize}")
        print(f"Timestamp: {datetime.now()}")

    try:
        # 1. Carregar e preparar dados
        df, submissao_amostra = load_and_prepare_data(args.verbose)

        # 2. Aplicar features
        df = apply_features(df, args.verbose)

        # 3. Validação (opcional)
        if args.validation:
            validation_results = run_validation(df, args.model, args.optimize, args.verbose)

            if args.verbose:
                print("\nResultados da Validação:")
                for model_name, metrics in validation_results.items():
                    print(f"{model_name}: WMAPE {metrics['wmape']:.4f}")

        # 4. Treinamento final e predição
        predictions, ids = train_final_model_and_predict(
            df, submissao_amostra, args.model, args.optimize, args.verbose
        )

        # 5. Salvar submissão
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        submission = save_submission(predictions, ids, args.output)

        if args.verbose:
            print(f"\n✅ Pipeline executado com sucesso!")
            print(f"Submissão salva em: {args.output}")
            print(f"Número de predições: {len(predictions)}")

        # Log do experimento
        log_experiment(
            model_name=args.model,
            params={'optimize': args.optimize, 'validation': args.validation},
            metrics={'predictions_count': len(predictions), 'avg_prediction': predictions.mean()},
            filename='experiments.log'
        )

    except Exception as e:
        print(f"❌ Erro na execução do pipeline: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()