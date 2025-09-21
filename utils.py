"""
Funções utilitárias para o projeto de forecast de vendas.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


def load_data():
    """Carrega todos os datasets necessários."""
    print("Carregando dados...")

    # Carregar datasets
    vendas = pd.read_csv('data/vendas_treino.csv')
    produtos = pd.read_csv('data/produtos.csv')
    pdv = pd.read_csv('data/pdv.csv')
    submissao_amostra = pd.read_csv('data/submissao_amostra.csv')

    print(f"Vendas: {vendas.shape}")
    print(f"Produtos: {produtos.shape}")
    print(f"PDV: {pdv.shape}")
    print(f"Submissão amostra: {submissao_amostra.shape}")

    return vendas, produtos, pdv, submissao_amostra


def prepare_base_data(vendas, produtos, pdv):
    """Prepara dados base com joins e limpeza inicial."""
    print("Preparando dados base...")

    # Join com produtos
    df = vendas.merge(produtos, on='produto_id', how='left')

    # Join com PDV
    df = df.merge(pdv, on='pdv_id', how='left')

    # Converter data
    df['data'] = pd.to_datetime(df['data'])

    # Ordenar por data
    df = df.sort_values(['pdv_id', 'produto_id', 'data']).reset_index(drop=True)

    print(f"Dados base preparados: {df.shape}")
    return df


def create_time_features(df):
    """Cria features temporais básicas."""
    print("Criando features temporais...")

    df['ano'] = df['data'].dt.year
    df['mes'] = df['data'].dt.month
    df['dia'] = df['data'].dt.day
    df['dia_semana'] = df['data'].dt.dayofweek
    df['semana_ano'] = df['data'].dt.isocalendar().week

    return df


def encode_categorical_features(df):
    """Codifica features categóricas."""
    print("Codificando features categóricas...")

    # Label encoding para categorias
    from sklearn.preprocessing import LabelEncoder

    # Categoria do produto
    le_categoria = LabelEncoder()
    df['produto_categoria_encoded'] = le_categoria.fit_transform(df['categoria'].fillna('Unknown'))

    # Região do PDV
    le_regiao = LabelEncoder()
    df['pdv_regiao_encoded'] = le_regiao.fit_transform(df['regiao'].fillna('Unknown'))

    return df


def calculate_wmape(y_true, y_pred):
    """Calcula WMAPE (Weighted Mean Absolute Percentage Error)."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Evitar divisão por zero
    mask = y_true != 0

    if mask.sum() == 0:
        return np.inf

    wmape = np.sum(np.abs(y_true[mask] - y_pred[mask])) / np.sum(y_true[mask])
    return wmape


def create_validation_split(df, validation_weeks=4):
    """Cria split temporal para validação."""
    print(f"Criando split temporal (últimas {validation_weeks} semanas para validação)...")

    # Encontrar data de corte
    max_date = df['data'].max()
    cutoff_date = max_date - pd.Timedelta(weeks=validation_weeks)

    train_df = df[df['data'] <= cutoff_date].copy()
    val_df = df[df['data'] > cutoff_date].copy()

    print(f"Treino: {train_df.shape} (até {cutoff_date.date()})")
    print(f"Validação: {val_df.shape} (após {cutoff_date.date()})")

    return train_df, val_df


def create_submission_data(df_base, submissao_amostra):
    """Cria dataset para submissão com features aplicadas."""
    print("Preparando dados para submissão...")

    # Extrair informações da submissão
    subm_data = []

    for _, row in submissao_amostra.iterrows():
        # Parse do ID: format pdv_produto_semana
        parts = row['id'].split('_')
        pdv_id = int(parts[0])
        produto_id = int(parts[1])
        semana = int(parts[2])

        # Converter semana para data (2023)
        data = pd.to_datetime(f'2023-01-01') + pd.Timedelta(weeks=semana-1)

        subm_data.append({
            'id': row['id'],
            'pdv_id': pdv_id,
            'produto_id': produto_id,
            'data': data,
            'quantidade': 0  # Placeholder
        })

    df_subm = pd.DataFrame(subm_data)

    # Merge com dados históricos para aplicar features
    df_combined = pd.concat([df_base, df_subm], ignore_index=True)
    df_combined = df_combined.sort_values(['pdv_id', 'produto_id', 'data']).reset_index(drop=True)

    return df_combined, df_subm


def create_baseline_prediction(df_train, df_pred):
    """Cria predição baseline (média das últimas 4 semanas)."""
    print("Criando predição baseline...")

    baseline_preds = []

    for _, row in df_pred.iterrows():
        # Filtrar histórico para o PDV/produto específico
        hist = df_train[
            (df_train['pdv_id'] == row['pdv_id']) &
            (df_train['produto_id'] == row['produto_id'])
        ].copy()

        if len(hist) >= 4:
            # Média das últimas 4 semanas
            pred = hist['quantidade'].tail(4).mean()
        elif len(hist) > 0:
            # Se tem menos de 4 semanas, usar a média disponível
            pred = hist['quantidade'].mean()
        else:
            # Se não tem histórico, usar 0
            pred = 0

        baseline_preds.append(max(0, pred))  # Garantir não-negatividade

    return np.array(baseline_preds)


def save_submission(predictions, ids, filename):
    """Salva submissão no formato correto."""
    submission = pd.DataFrame({
        'id': ids,
        'quantidade': predictions
    })

    submission.to_csv(filename, index=False)
    print(f"Submissão salva em: {filename}")
    return submission


def print_validation_metrics(y_true, y_pred, model_name="Modelo"):
    """Imprime métricas de validação."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    wmape = calculate_wmape(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    print(f"\n{model_name} - Métricas de Validação:")
    print(f"  WMAPE: {wmape:.4f}")
    print(f"  MAE: {mae:.2f}")
    print(f"  RMSE: {rmse:.2f}")

    return {'wmape': wmape, 'mae': mae, 'rmse': rmse}


def log_experiment(model_name, params, metrics, filename="experiments.log"):
    """Log dos experimentos realizados."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    log_entry = f"""
{timestamp} - {model_name}
Parâmetros: {params}
Métricas: {metrics}
{'='*50}
"""

    with open(filename, 'a') as f:
        f.write(log_entry)