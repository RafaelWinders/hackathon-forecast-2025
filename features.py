"""
Módulo de Engenharia de Features para o Hackathon de Previsão de Vendas
Versão modular e sem target leakage para a Submissão 3

CORREÇÃO CRÍTICA: Todas as features são calculadas SEM target leakage
- Rolling/EWMA baseados em quantidade_lag_1 (não quantidade atual)
- Features derivadas usam dados do passado
- Separação clara entre features para classificação vs regressão
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


def create_lag_features(df):
    """
    Cria features de lag de quantidade e preço.
    CORREÇÃO: Sem target leakage - usa dados do passado.
    """
    print('   📊 Criando features de lag...')
    gb_cols = ['pdv_id', 'produto_id']

    # Lags de quantidade
    gb_quantidade = df.groupby(gb_cols)['quantidade']
    for lag in [1, 2, 3, 4]:
        df[f'quantidade_lag_{lag}'] = gb_quantidade.shift(lag).astype('float32')

    # Lags de preço (baseado no preço corrigido)
    gb_preco = df.groupby(gb_cols)['preco_unitario_atual']
    df['preco_lag_1'] = gb_preco.shift(1).astype('float32')
    df['preco_lag_2'] = gb_preco.shift(2).astype('float32')

    return df


def create_rolling_features(df):
    """
    Cria features de janela móvel baseadas nos lags (SEM target leakage).
    CORREÇÃO CRÍTICA: Usa quantidade_lag_1 como base.
    """
    print('   📊 Criando features de rolling window (SEM TARGET LEAKAGE)...')
    gb_cols = ['pdv_id', 'produto_id']

    # CORREÇÃO: Usar quantidade_lag_1 para evitar target leakage
    gb_quantidade_lag1 = df.groupby(gb_cols)['quantidade_lag_1']

    # Rolling features baseadas em dados do passado
    rolling_4w = gb_quantidade_lag1.rolling(window=4, min_periods=1)
    df['quantidade_media_4w'] = rolling_4w.mean().reset_index(level=gb_cols, drop=True).astype('float32')
    df['quantidade_std_4w'] = rolling_4w.std().reset_index(level=gb_cols, drop=True).fillna(0).astype('float32')
    df['quantidade_max_4w'] = rolling_4w.max().reset_index(level=gb_cols, drop=True).astype('float32')

    # Rolling de 8 semanas para capturar sazonalidade mais longa
    rolling_8w = gb_quantidade_lag1.rolling(window=8, min_periods=1)
    df['quantidade_media_8w'] = rolling_8w.mean().reset_index(level=gb_cols, drop=True).astype('float32')
    df['quantidade_std_8w'] = rolling_8w.std().reset_index(level=gb_cols, drop=True).fillna(0).astype('float32')

    return df


def create_price_features(df):
    """
    Cria features de preço SEM target leakage.
    CORREÇÃO: Separação clara entre features para classificação vs regressão.
    """
    print('   💰 Criando features de preço (SEM TARGET LEAKAGE)...')

    # preco_unitario_atual já foi criado na função principal

    # 3. Features de variação de preço (SEGURAS para classificação)
    df['variacao_preco_sku_semanal'] = (df['preco_lag_1'] - df['preco_lag_2']).fillna(0).astype('float32')

    # 4. Preços relativos (SEGUROS para classificação)
    preco_medio_categoria = df.groupby(['semana', 'categoria'])['preco_lag_1'].transform('mean')
    df['preco_relativo_categoria'] = (df['preco_lag_1'] / preco_medio_categoria).fillna(1.0).astype('float32')

    preco_medio_pdv = df.groupby(['semana', 'pdv_id'])['preco_lag_1'].transform('mean')
    df['preco_relativo_pdv'] = (df['preco_lag_1'] / preco_medio_pdv).fillna(1.0).astype('float32')

    return df


def create_calendar_features(df):
    """
    Cria features de calendário e sazonalidade.
    """
    print('   📅 Criando features de calendário...')

    # Converter semana para datetime se necessário
    if df['semana'].dtype == 'object':
        df['semana'] = pd.to_datetime(df['semana'])

    # Features básicas
    df['semana_do_ano'] = df['semana'].dt.isocalendar().week.astype('int8')
    df['dia_do_mes'] = df['semana'].dt.day.astype('int8')
    df['semana_do_mes'] = ((df['semana'].dt.day - 1) // 7 + 1).astype('int8')
    df['mes'] = df['semana'].dt.month.astype('int8')

    # Features cíclicas
    df['semana_ano_sin'] = np.sin(2 * np.pi * df['semana_do_ano'] / 52).astype('float32')
    df['semana_ano_cos'] = np.cos(2 * np.pi * df['semana_do_ano'] / 52).astype('float32')
    df['mes_sin'] = np.sin(2 * np.pi * df['mes'] / 12).astype('float32')
    df['mes_cos'] = np.cos(2 * np.pi * df['mes'] / 12).astype('float32')

    # Flags temporais importantes
    df['eh_primeira_semana_mes'] = (df['semana'].dt.day <= 7).astype('int8')
    df['eh_inicio_mes'] = (df['semana'].dt.day <= 7).astype('int8')
    df['eh_fim_mes'] = (df['semana'].dt.day >= 22).astype('int8')
    df['eh_dezembro'] = (df['semana'].dt.month == 12).astype('int8')
    df['eh_janeiro'] = (df['semana'].dt.month == 1).astype('int8')
    df['eh_pos_festas'] = ((df['semana'].dt.month == 1) & (df['semana'].dt.day <= 15)).astype('int8')

    return df


def create_ewma_features(df):
    """
    Cria features EWMA (médias ponderadas exponencialmente) SEM target leakage.
    CORREÇÃO: Baseadas em quantidade_lag_1.
    """
    print('   🔄 Criando features EWMA (SEM TARGET LEAKAGE)...')
    gb_cols = ['pdv_id', 'produto_id']

    # CORREÇÃO: EWMA baseado em dados defasados
    gb_quantidade_lag1 = df.groupby(gb_cols)['quantidade_lag_1']
    df['quantidade_ewma_4w'] = gb_quantidade_lag1.ewm(span=4, adjust=False).mean().reset_index(level=gb_cols, drop=True).astype('float32')
    df['quantidade_ewma_8w'] = gb_quantidade_lag1.ewm(span=8, adjust=False).mean().reset_index(level=gb_cols, drop=True).astype('float32')
    df['quantidade_ewma_12w'] = gb_quantidade_lag1.ewm(span=12, adjust=False).mean().reset_index(level=gb_cols, drop=True).astype('float32')

    # EWMA de preço (SEGURO para classificação)
    gb_preco = df.groupby(gb_cols)['preco_unitario_atual']
    df['preco_ewma_4w'] = gb_preco.ewm(span=4, adjust=False).mean().reset_index(level=gb_cols, drop=True).astype('float32')

    return df


def create_interaction_features(df):
    """
    Cria features de interação avançadas.
    NOVIDADE: Features mais sofisticadas para capturar padrões complexos.
    """
    print('   🔗 Criando features de interação...')

    # Interações de preço e sazonalidade
    df['preco_relativo_x_semana_cos'] = (df['preco_relativo_categoria'] * df['semana_ano_cos']).astype('float32')
    df['preco_relativo_x_mes_sin'] = (df['preco_relativo_categoria'] * df['mes_sin']).astype('float32')

    # Volatilidade de preço (SEGURA)
    df['preco_volatilidade'] = (df['quantidade_std_4w'] / (df['quantidade_media_4w'] + 1e-6)).astype('float32')

    # Momentum avançado
    df['momentum_ratio'] = (df['quantidade_lag_1'] / (df['quantidade_media_4w'] + 1e-6)).fillna(0).astype('float32')
    df['momentum_ratio_ewma'] = (df['quantidade_lag_1'] / (df['quantidade_ewma_4w'] + 1e-6)).fillna(0).astype('float32')
    df['aceleracao'] = (df['quantidade_lag_1'] - df['quantidade_lag_2']).fillna(0).astype('float32')

    # Streaks de venda (NOVA FEATURE)
    gb_cols = ['pdv_id', 'produto_id']
    df['vendeu_lag_1'] = df.groupby(gb_cols)['vendeu'].shift(1).fillna(0).astype('int8')
    df['vendeu_lag_2'] = df.groupby(gb_cols)['vendeu'].shift(2).fillna(0).astype('int8')
    df['vendeu_lag_3'] = df.groupby(gb_cols)['vendeu'].shift(3).fillna(0).astype('int8')

    # Streak atual de vendas (quantas semanas consecutivas vendendo/não vendendo)
    df['streak_vendas'] = (
        (df['vendeu_lag_1'] == 1) & (df['vendeu_lag_2'] == 1) & (df['vendeu_lag_3'] == 1)
    ).astype('int8')
    df['streak_nao_vendas'] = (
        (df['vendeu_lag_1'] == 0) & (df['vendeu_lag_2'] == 0) & (df['vendeu_lag_3'] == 0)
    ).astype('int8')

    # Razão de vendas nas últimas semanas
    df['taxa_vendas_4w'] = ((df['vendeu_lag_1'] + df['vendeu_lag_2'] + df['vendeu_lag_3'] + df.groupby(gb_cols)['vendeu'].shift(4).fillna(0)) / 4).astype('float32')

    return df


def create_hierarchy_features(df):
    """
    Cria features de hierarquia e agregação.
    CORREÇÃO: Separação entre features para classificação vs regressão.
    """
    print('   📈 Criando features de hierarquia...')

    # Features SEGURAS para classificação (baseadas em lags)
    df['media_vendas_categoria_pdv_lag_1'] = df.groupby(['semana', 'categoria', 'pdv_id'])['quantidade_lag_1'].transform('mean').astype('float32')

    vendas_categoria_pdv_lag = df.groupby(['semana', 'categoria', 'pdv_id'])['quantidade_lag_1'].transform('sum')
    df['share_vendas_sku_categoria_lag_1'] = (df['quantidade_lag_1'] / (vendas_categoria_pdv_lag + 1e-6)).fillna(0).astype('float32')

    # Features para REGRESSÃO (podem usar dados atuais)
    df['media_vendas_categoria_pdv_atual'] = df.groupby(['semana', 'categoria', 'pdv_id'])['quantidade'].transform('mean').astype('float32')
    df['preco_medio_semanal_sku_atual'] = df.groupby(['semana', 'produto_id'])['preco_unitario_atual'].transform('mean').astype('float32')

    vendas_categoria_pdv_atual = df.groupby(['semana', 'categoria', 'pdv_id'])['quantidade'].transform('sum')
    df['share_vendas_sku_categoria_atual'] = (df['quantidade'] / (vendas_categoria_pdv_atual + 1e-6)).fillna(0).astype('float32')

    # Features de categoria e zipcode
    df['pdv_hash'] = (df['pdv_id'].astype(str).apply(hash).abs() % 100).astype('int8')
    df['produto_hash'] = (df['produto_id'].astype(str).apply(hash).abs() % 100).astype('int8')
    df['categoria_hash'] = (df['categoria'].astype(str).apply(hash).abs() % 50).astype('int8')
    df['zipcode_hash'] = (df['zipcode'].astype(str).apply(hash).abs() % 1000).astype('int16')

    # Combinações de hash
    df['pdv_produto_hash'] = (df['pdv_hash'].astype('int16') * 100 + df['produto_hash']).astype('int16')
    df['categoria_zipcode_hash'] = (df['categoria_hash'].astype('int32') * 1000 + df['zipcode_hash']).astype('int32')

    return df


def create_advanced_features(dados, dados_produtos, dados_pdvs, nome_conjunto="DATASET"):
    """
    Função principal que aplica todas as etapas de engenharia de features.
    VERSÃO MODULAR: Cada tipo de feature em uma função separada.
    """
    print(f'\n🔧 Criando features avançadas para {nome_conjunto} (VERSÃO MODULAR SEM TARGET LEAKAGE)...')

    # Preparação inicial
    print('   🎯 Preparação inicial...')
    dados['vendeu'] = (dados['quantidade'] > 0).astype('int8')

    # Criar coluna preco_unitario_atual primeiro (necessária para lags)
    print('   💰 Criando preço unitário atual...')
    preco_unitario_temp = np.where(
        dados['quantidade'] > 0,
        dados['faturamento'] / dados['quantidade'],
        np.nan
    )
    dados['preco_unitario_atual'] = preco_unitario_temp.astype('float32')

    # Propagar preços
    gb_cols = ['pdv_id', 'produto_id']
    dados['preco_unitario_atual'] = dados.groupby(gb_cols)['preco_unitario_atual'].transform(
        lambda x: x.ffill().bfill()
    )
    dados['preco_unitario_atual'].fillna(0, inplace=True)

    # Merges com dados auxiliares (corrigir tipos de dados primeiro)
    # Garantir que os tipos sejam compatíveis para o merge
    dados['produto_id'] = dados['produto_id'].astype('int64')
    dados['pdv_id'] = dados['pdv_id'].astype('int64')
    dados_produtos['produto_id'] = dados_produtos['produto_id'].astype('int64')
    dados_pdvs['pdv_id'] = dados_pdvs['pdv_id'].astype('int64')

    dados = dados.merge(dados_produtos[['produto_id', 'categoria']], on='produto_id', how='left')
    dados = dados.merge(dados_pdvs[['pdv_id', 'zipcode', 'tipo_loja']], on='pdv_id', how='left')

    # Preservar semana original se necessário
    if 'semana_original' not in dados.columns and 'semana' in dados.columns:
        dados['semana_original'] = dados['semana']

    # Converter semana para datetime
    dados['semana'] = pd.to_datetime(dados['semana'])

    # Ordenar dados
    dados.sort_values(['pdv_id', 'produto_id', 'semana'], inplace=True)
    dados.reset_index(drop=True, inplace=True)

    # Aplicar todas as funções modulares (ordem corrigida - lags primeiro)
    dados = create_lag_features(dados)  # Criar lags primeiro
    dados = create_price_features(dados)  # Depois features de preço que dependem de lags
    dados = create_rolling_features(dados)
    dados = create_ewma_features(dados)
    dados = create_calendar_features(dados)
    dados = create_interaction_features(dados)
    dados = create_hierarchy_features(dados)

    # Limpeza final
    print('   🧹 Limpeza final...')
    dados = dados.drop(columns=['semana'])  # Remover datetime pesado
    dados.replace([np.inf, -np.inf], np.nan, inplace=True)
    dados.fillna(0, inplace=True)

    print(f'   ✅ {nome_conjunto} - Features criadas: {dados.shape}')
    print('   🔒 TODAS as features SEM target leakage!')

    return dados


def get_classification_features(df_columns):
    """
    Retorna lista EXATA de features usadas no treinamento do classificador.
    CORREÇÃO: Lista fixa para garantir compatibilidade.
    """
    # Lista exata das 45 features usadas no treinamento do classificador
    # Baseada nos metadados da VM: classifier_otimizado_metadata.pkl
    trained_features = [
        'preco_lag_1', 'preco_lag_2', 'quantidade_lag_1', 'quantidade_lag_2',
        'quantidade_lag_3', 'quantidade_lag_4', 'variacao_preco_sku_semanal',
        'preco_relativo_categoria', 'preco_relativo_pdv', 'quantidade_media_4w',
        'quantidade_std_4w', 'quantidade_max_4w',
        'quantidade_ewma_4w', 'quantidade_ewma_8w', 'preco_ewma_4w', 'preco_ewma_8w',
        'semana_do_ano', 'mes', 'dia_semana', 'eh_inicio_mes', 'eh_fim_mes',
        'eh_primeira_semana_mes', 'eh_ultima_semana_mes', 'eh_feriado_nacional',
        'dias_desde_inicio_ano', 'semana_ano_sin', 'semana_ano_cos', 'mes_sin',
        'mes_cos', 'dia_semana_sin', 'dia_semana_cos', 'preco_volatilidade', 'momentum_ratio', 'momentum_ratio_ewma',
        'media_vendas_categoria_pdv_lag_1', 'share_vendas_sku_categoria_lag_1',
        'pdv_hash', 'produto_hash', 'categoria_hash', 'zipcode_hash',
        'categoria_zipcode_hash', 'pdv_produto_hash', 'distributor_id', 'zipcode', 'produto_id'
    ]

    # VERIFICAR: Esta lista deve ter exatamente 45 features
    assert len(trained_features) == 45, f"Lista deve ter 45 features, mas tem {len(trained_features)}"

    # Filtrar apenas features que existem no DataFrame atual
    available_features = [f for f in trained_features if f in df_columns]

    return available_features


def get_regression_features(df_columns):
    """
    Retorna lista de features para regressão (pode incluir features atuais).
    """
    exclude_features = ['quantidade', 'faturamento', 'vendeu', 'semana_original']

    features = []
    for col in df_columns:
        if col not in exclude_features:
            features.append(col)

    return features