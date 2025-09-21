"""
Script para garantir consistência de features entre classificador e regressor
PROBLEMA: Inconsistência de 25 vs 27 features invalida a submissão
"""

def get_consistent_features():
    """
    Retorna lista de features consistentes para ambos os modelos
    """
    # Features core sempre presentes
    core_features = [
        'quantidade_lag_1',
        'quantidade_lag_2',
        'quantidade_lag_3',
        'quantidade_lag_4',
        'quantidade_media_4w',
        'quantidade_std_4w',
        'quantidade_max_4w',
        'quantidade_min_4w',
        'quantidade_ewma_4w',
        'preco_lag_1',
        'preco_lag_2',
        'semanas_sem_venda_consecutivas_lag_1',
        'vendeu_lag_1',
        'vendeu_lag_2'
    ]

    # Features de calendário
    calendar_features = [
        'semana_do_ano',
        'mes',
        'dia_do_mes',
        'mes_sin',
        'mes_cos',
        'semana_ano_sin',
        'semana_ano_cos',
        'eh_inicio_mes',
        'eh_fim_mes',
        'eh_janeiro'
    ]

    # Features categóricas
    categorical_features = [
        'zipcode',
        'distributor_id_hash',
        'categoria_hash',
        'tipo_loja_hash',
        'produto_id_hash',
        'pdv_id_hash'
    ]

    # Features de target encoding
    target_encoding_features = [
        'zipcode_target_enc_quantidade',
        'categoria_target_enc_quantidade',
        'tipo_loja_target_enc_quantidade',
        'pdv_id_target_enc',
        'produto_id_target_enc'
    ]

    # Combinar todas - EXATAMENTE 25 features
    all_features = (
        core_features[:10] +  # 10 features core
        calendar_features[:5] +  # 5 features calendário
        target_encoding_features[:5] +  # 5 features target encoding
        categorical_features[:5]  # 5 features categóricas
    )

    return all_features[:25]  # Garantir exatamente 25


def apply_feature_engineering(df, features_list):
    """
    Aplica feature engineering garantindo que todas as features existam
    """
    # Criar features que podem estar faltando
    if 'mes_sin' not in df.columns and 'mes' in df.columns:
        df['mes_sin'] = np.sin(2 * np.pi * df['mes'] / 12)
        df['mes_cos'] = np.cos(2 * np.pi * df['mes'] / 12)

    if 'semana_ano_sin' not in df.columns and 'semana_do_ano' in df.columns:
        df['semana_ano_sin'] = np.sin(2 * np.pi * df['semana_do_ano'] / 52)
        df['semana_ano_cos'] = np.cos(2 * np.pi * df['semana_do_ano'] / 52)

    if 'eh_janeiro' not in df.columns and 'mes' in df.columns:
        df['eh_janeiro'] = (df['mes'] == 1).astype(int)

    # Hash features se necessário
    for col in ['distributor_id', 'categoria', 'tipo_loja', 'produto_id', 'pdv_id']:
        hash_col = f'{col}_hash'
        if hash_col not in df.columns and col in df.columns:
            df[hash_col] = df[col].astype(str).apply(lambda x: hash(x) % 10000).astype('int16')

    # Garantir que todas as features existam
    for feat in features_list:
        if feat not in df.columns:
            print(f"⚠️ Feature {feat} não existe, criando com zeros...")
            df[feat] = 0

    return df[features_list]


# Para usar no notebook:
# from fix_features import get_consistent_features, apply_feature_engineering
# features = get_consistent_features()
# X_train = apply_feature_engineering(train_df, features)
# X_val = apply_feature_engineering(val_df, features)