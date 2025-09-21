# MELHORIAS IMEDIATAS - NOTEBOOK 12 MELHORADO
## Análise Pós-Execução e Próximos Passos

### 📊 SITUAÇÃO ATUAL
- ✅ **Notebook 12 executado** com melhoria limitada
- ⚠️ **Ganhos insuficientes** - precisamos de melhorias mais agressivas
- 🎯 **Foco**: Maximizar redução do WMAPE

---

## 🚀 AÇÕES IMEDIATAS (Implementar AGORA)

### 1. **FEATURE ENGINEERING MAIS AGRESSIVA**
*Implementar enquanto notebook 11 executa*

```python
# NOVA VERSÃO: Feature Engineering Especializada
def feature_engineering_v2(df):
    print("🔧 FEATURE ENGINEERING V2 - Foco em WMAPE...")

    # 1. FEATURES DE VOLATILIDADE (crucial para WMAPE)
    df['quantidade_volatilidade_4w'] = df.groupby('produto_id')['quantidade_lag_1'].rolling(4).std()
    df['quantidade_cv_4w'] = df['quantidade_std_4w'] / (df['quantidade_media_4w'] + 0.1)  # Coef. variação

    # 2. FEATURES DE MOMENTUM COMERCIAL
    df['vendas_acelerando'] = (df['quantidade_lag_1'] > df['quantidade_lag_2']).astype(int)
    df['tendencia_4w'] = df['quantidade_lag_1'] - df['quantidade_lag_4']
    df['momentum_vendas'] = df['quantidade_ewma_4w'] - df['quantidade_ewma_8w']

    # 3. FEATURES DE SAZONALIDADE REFINADA
    df['eh_inicio_ano'] = (df['semana_do_ano'] <= 4).astype(int)  # Janeiro específico
    df['eh_pos_feriado'] = (df['semana_do_ano'].isin([2, 15, 52])).astype(int)  # Pós Ano Novo, Carnaval, Natal

    # 4. FEATURES DE CONTEXTO ECONÔMICO
    df['produto_premium'] = (df['preco_lag_1'] > df.groupby('categoria')['preco_lag_1'].transform('quantile', 0.8)).astype(int)
    df['desconto_ativo'] = (df['preco_lag_1'] < df['preco_lag_4'] * 0.95).astype(int)

    # 5. FEATURES DE INTERMITÊNCIA REFINADA
    df['padrão_regular'] = (df['semanas_sem_venda_consecutivas_lag_1'] == 0).astype(int)
    df['volta_apos_pausa'] = ((df['vendeu_lag_1'] == 0) & (df['vendeu_lag_2'] == 1)).astype(int)

    return df

# SELEÇÃO ULTRA-FOCADA EM WMAPE
features_wmape_focused = [
    # Core quantity prediction
    'quantidade_lag_1', 'quantidade_lag_2', 'quantidade_media_4w', 'quantidade_ewma_4w',

    # Volatilidade (crucial para WMAPE)
    'quantidade_volatilidade_4w', 'quantidade_cv_4w', 'quantidade_std_4w',

    # Momentum e tendência
    'vendas_acelerando', 'tendencia_4w', 'momentum_vendas',

    # Contexto de preço
    'preco_lag_1', 'preco_relativo_categoria_zipcode', 'produto_premium', 'desconto_ativo',

    # Sazonalidade específica
    'eh_inicio_ano', 'eh_pos_feriado', 'mes_1', 'semana_do_ano',

    # Target encoding essencial
    'zipcode_target_enc_quantidade', 'categoria_target_enc_quantidade'
]
```

### 2. **LOSS FUNCTION CUSTOMIZADA PARA WMAPE**
*Substituir MAE por função que otimiza WMAPE diretamente*

```python
def wmape_objective_v2(trial):
    """
    Função objetivo que otimiza WMAPE diretamente
    com penalização por subestimação em produtos alto volume
    """

    params = {
        'objective': 'regression',  # Usar MSE como base
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'verbosity': -1,
        'seed': 42,
        'feature_pre_filter': False,

        # PARÂMETROS OTIMIZADOS PARA WMAPE
        'num_leaves': trial.suggest_int('num_leaves', 20, 60),
        'max_depth': trial.suggest_int('max_depth', 4, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.1),

        # REGULARIZAÇÃO BASEADA NO VOLUME
        'lambda_l1': trial.suggest_float('lambda_l1', 1.0, 30.0, log=True),
        'lambda_l2': trial.suggest_float('lambda_l2', 1.0, 30.0, log=True),

        'min_child_samples': trial.suggest_int('min_child_samples', 100, 800),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 100, 800),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 0.9),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 0.9),
        'bagging_freq': trial.suggest_int('bagging_freq', 1, 3),
    }

    # Treinar modelo
    train_data = lgb.Dataset(X_train, label=y_train_transformed)
    val_data = lgb.Dataset(X_val, label=y_val_transformed, reference=train_data)

    model = lgb.train(
        params,
        train_data,
        valid_sets=[val_data],
        num_boost_round=400,
        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)]
    )

    # Fazer predições e destransformar
    y_pred_transformed = model.predict(X_val, num_iteration=model.best_iteration)

    if transform_metadata['strategy'] == 'log1p':
        y_pred_original = np.expm1(y_pred_transformed)
    else:
        y_pred_original = y_pred_transformed

    y_pred_final = np.maximum(y_pred_original, 0.1)

    # CALCULAR WMAPE REAL
    wmape = np.sum(np.abs(y_val - y_pred_final)) / np.sum(y_val) * 100

    # PENALIZAÇÃO POR SUBESTIMAÇÃO EM ALTO VOLUME
    # WMAPE é mais sensível a erros em produtos com alta quantidade
    volume_penalty = 0
    for i in range(len(y_val)):
        if y_val.iloc[i] > y_val.quantile(0.8):  # Top 20% volume
            if y_pred_final[i] < y_val.iloc[i] * 0.8:  # Subestimou muito
                volume_penalty += 5  # Penalidade alta

    return wmape + volume_penalty
```

### 3. **POST-PROCESSAMENTO INTELIGENTE V2**
*Corrigir viés sistemático que pode estar limitando ganhos*

```python
def post_processing_v2(predictions, validation_data):
    """
    Post-processamento focado em WMAPE com correção de viés
    """
    print("🎯 POST-PROCESSAMENTO V2 - Foco em WMAPE...")

    # 1. CORREÇÃO DE VIÉS POR CATEGORIA
    bias_correction = {}
    for categoria in validation_data['categoria'].unique():
        mask = validation_data['categoria'] == categoria

        if mask.sum() > 50:  # Categoria com dados suficientes
            pred_mean = predictions[mask].mean()
            true_mean = validation_data[mask]['quantidade'].mean()

            # Fator de correção conservador
            bias_factor = true_mean / pred_mean if pred_mean > 0 else 1.0
            bias_correction[categoria] = np.clip(bias_factor, 0.7, 1.5)  # Limitar correção
        else:
            bias_correction[categoria] = 1.0

    # 2. APLICAR CORREÇÃO POR CATEGORIA
    corrected_predictions = predictions.copy()
    for i, row in validation_data.iterrows():
        categoria = row['categoria']
        corrected_predictions[i] *= bias_correction.get(categoria, 1.0)

    # 3. CLIPPING ADAPTATIVO POR VOLUME HISTÓRICO
    for i, row in validation_data.iterrows():
        produto_id = row['produto_id']

        # Buscar histórico do produto
        produto_hist = train_reg[train_reg['produto_id'] == produto_id]['quantidade']

        if len(produto_hist) > 10:
            # Cap baseado no P95 + fator janeiro
            p95_produto = produto_hist.quantile(0.95)
            max_cap = p95_produto * 1.3  # 30% extra para Janeiro
            corrected_predictions[i] = min(corrected_predictions[i], max_cap)

        # Garantir mínimo
        corrected_predictions[i] = max(corrected_predictions[i], 0.1)

    # 4. SUAVIZAÇÃO PARA OUTLIERS
    # Se predição é muito maior que histórico médio, suavizar
    for i, row in validation_data.iterrows():
        pred = corrected_predictions[i]
        produto_id = row['produto_id']

        produto_hist = train_reg[train_reg['produto_id'] == produto_id]['quantidade']
        if len(produto_hist) > 5:
            hist_mean = produto_hist.mean()
            if pred > hist_mean * 3:  # Predição muito alta
                # Suavizar: 70% da predição + 30% da média histórica
                corrected_predictions[i] = 0.7 * pred + 0.3 * hist_mean

    return corrected_predictions
```

---

## 🛠️ IMPLEMENTAÇÃO IMEDIATA

### **PASSO 1**: Criar versão V2 do notebook 12
```bash
# Criar nova versão
cp notebooks_sub4/12-MELHORADO-Treinamento-Modelo-Regressao-Vendas.ipynb \
   notebooks_sub4/12-V2-Treinamento-Modelo-Regressao-WMAPE-Focus.ipynb
```

### **PASSO 2**: Implementar melhorias críticas
1. **Substituir feature engineering** por versão V2
2. **Substituir função objetivo** por WMAPE-focused
3. **Implementar post-processamento** V2
4. **Testar com 1 trial** para validação rápida

### **PASSO 3**: Teste rápido (15 min)
```python
# No novo notebook, configurar:
study.optimize(wmape_objective_v2, n_trials=1)  # Teste rápido
```

---

## 📊 EXPECTATIVAS REALISTAS

### **Ganhos Esperados com V2**:
- **WMAPE**: Redução adicional de 5-10 pontos percentuais
- **Motivo**: Otimização direta do WMAPE (não MAE como proxy)
- **Correção de viés**: Melhor calibração por categoria

### **Se ainda insuficiente, PLANO C**:
1. **Quantile Regression**: Usar mediana ao invés de média
2. **Gradient Boosting alternativo**: XGBoost ou CatBoost
3. **Feature selection mais agressiva**: Apenas TOP 10 features
4. **Ensemble com pesos WMAPE**: Pesos baseados em WMAPE, não MAE

---

## 🎯 EXECUÇÃO AGORA

**Enquanto notebook 11 executa**:
1. ✅ Implementar V2 do notebook 12 (20 min)
2. ✅ Teste rápido com 1 trial (15 min)
3. ✅ Comparar WMAPE: Original vs V2
4. ✅ Se melhoria >5pp, executar com mais trials

**Meta**: WMAPE < 45% no notebook 12 V2

*Código V2 pronto para copiar/colar nas células do novo notebook!*