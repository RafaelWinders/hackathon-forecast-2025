# PLANO DE MELHORIA NOTEBOOK 12 MELHORADO
## Análise de Performance e Próximos Passos

### 📊 STATUS ATUAL (Notebook 12 MELHORADO)

#### ✅ Melhorias Já Implementadas:
- ✅ **Features**: 10 → 25 features (correlação baseada)
- ✅ **Target Engineering**: Log1p (skew: 5.27 → 1.62)
- ✅ **Overfitting**: Controlado (0.5% com validação temporal)
- ✅ **Ensemble**: 3 modelos (conservador/otimizado/agressivo)
- ✅ **Post-processamento**: Clipping + calibração

#### 📈 Resultados Parciais Observados:
- **Validação Temporal**: MAE 0.237 ± 0.000 (muito estável)
- **Overfitting**: 0.5% (excelente controle)
- **Target Engineering**: Log1p escolhido automaticamente
- **Ensemble**: Modelo agressivo performou melhor

---

## 🎯 PRÓXIMAS MELHORIAS CRÍTICAS

### 1. **OTIMIZAÇÃO DE FEATURES** (Alto Impacto)

#### 🔍 Problemas Identificados:
- Features ainda baseadas apenas em correlação simples
- Possível redundância entre features lag/rolling/ewma
- Falta análise de importância vs correlação

#### 🛠️ Solução:
```python
# Implementar seleção multi-critério
def feature_selection_avancada():
    # 1. Remover features altamente correlacionadas (>0.95)
    correlation_matrix = X_train.corr()
    high_corr_pairs = find_high_correlation(correlation_matrix, 0.95)

    # 2. Feature importance vs correlação
    importance_scores = []
    for feature in features:
        # Treinar modelo simples só com essa feature
        single_feature_score = train_single_feature_model(feature)
        importance_scores.append((feature, single_feature_score))

    # 3. Combinação ótima (não só TOP-N)
    selected_features = select_complementary_features(importance_scores)

    return selected_features
```

### 2. **REGULARIZAÇÃO ADAPTATIVA** (Médio Impacto)

#### 🔍 Problema:
- Regularização fixa pode ser sub-ótima para diferentes produtos/categorias
- Produtos com poucos dados precisam mais regularização

#### 🛠️ Solução:
```python
def regularizacao_adaptativa(trial, produto_stats):
    # Ajustar regularização baseada na quantidade de dados
    data_volume = produto_stats['total_samples']

    if data_volume < 1000:
        # Produtos com poucos dados: mais regularização
        l1_base, l2_base = 20.0, 20.0
    elif data_volume < 10000:
        # Produtos médios: regularização moderada
        l1_base, l2_base = 10.0, 10.0
    else:
        # Produtos com muitos dados: menos regularização
        l1_base, l2_base = 5.0, 5.0

    # Multiplicador do Optuna
    l1_mult = trial.suggest_float('l1_mult', 0.5, 2.0)
    l2_mult = trial.suggest_float('l2_mult', 0.5, 2.0)

    return l1_base * l1_mult, l2_base * l2_mult
```

### 3. **CAPPING INTELIGENTE POR CATEGORIA** (Alto Impacto)

#### 🔍 Problema Atual:
- Post-processamento usa clipping por produto
- Não considera sazonalidade de Janeiro
- Pode estar limitando predições legítimas

#### 🛠️ Solução:
```python
def capping_sazonal_inteligente():
    # Calcular percentis sazonais
    janeiro_historico = df[df['mes'] == 1]
    outros_meses = df[df['mes'] != 1]

    # Fator sazonal por categoria
    fator_janeiro = {}
    for categoria in df['categoria'].unique():
        jan_mean = janeiro_historico[categoria]['quantidade'].mean()
        outros_mean = outros_meses[categoria]['quantidade'].mean()
        fator_janeiro[categoria] = jan_mean / outros_mean if outros_mean > 0 else 1.2

    # Caps adaptativos
    caps_produto = {}
    for produto in df['produto_id'].unique():
        categoria = df[df['produto_id']==produto]['categoria'].iloc[0]
        base_cap = df[df['produto_id']==produto]['quantidade'].quantile(0.95)
        caps_produto[produto] = base_cap * fator_janeiro.get(categoria, 1.2)

    return caps_produto
```

### 4. **ENSEMBLE MAIS SOFISTICADO** (Médio Impacto)

#### 🔍 Problema Atual:
- Ensemble simples por peso baseado em performance
- Não considera especialização por tipo de produto

#### 🛠️ Solução:
```python
def ensemble_especializado():
    # Diferentes modelos para diferentes tipos
    models = {
        'produtos_alto_volume': modelo_menos_regularizado,
        'produtos_baixo_volume': modelo_mais_regularizado,
        'produtos_sazonais': modelo_com_features_temporais,
        'produtos_regulares': modelo_baseline
    }

    # Roteamento inteligente
    def predict_produto(produto_features):
        tipo_produto = classify_produto_type(produto_features)
        return models[tipo_produto].predict(produto_features)
```

### 5. **OTIMIZAÇÃO ESPECÍFICA PARA WMAPE** (Alto Impacto)

#### 🔍 Problema:
- Modelo otimizado para MAE, mas métrica final é WMAPE
- MAE trata todos os erros igualmente, WMAPE pesa por volume

#### 🛠️ Solução:
```python
def wmape_objective(trial):
    # Treinar modelo
    model = train_model(trial.suggest_params())

    # Avaliar WMAPE diretamente
    y_pred = model.predict(X_val)
    wmape = np.sum(np.abs(y_val - y_pred)) / np.sum(y_val) * 100

    # Penalizar predições muito baixas em produtos alto volume
    # (WMAPE penaliza mais subestimações em produtos grandes)
    volume_penalty = calculate_volume_penalty(y_val, y_pred)

    return wmape + volume_penalty
```

---

## 🚀 IMPLEMENTAÇÃO PRIORITÁRIA

### **SPRINT 1** (Enquanto notebook 11 roda):
1. **Feature Selection Avançada**
   - Remover redundância de features
   - Implementar seleção multi-critério
   - Target: 25 → 15-20 features mais informativas

2. **Capping Sazonal**
   - Implementar fatores de Janeiro por categoria
   - Substituir clipping global por adaptativo
   - Target: Permitir picos legítimos de Janeiro

### **SPRINT 2** (Próximas iterações):
3. **WMAPE-Optimized Objective**
   - Mudar função objetivo do Optuna
   - Adicionar penalizações por volume
   - Target: Otimização direta da métrica final

4. **Ensemble Especializado**
   - Modelos diferentes por tipo de produto
   - Roteamento inteligente
   - Target: Maior precisão por categoria

### **SPRINT 3** (Refinamentos):
5. **Regularização Adaptativa**
   - Ajustar por volume de dados do produto
   - Meta-aprendizado de hiperparâmetros
   - Target: Melhor generalização

---

## 📊 MÉTRICAS ESPERADAS

### Baseline Atual (Estimado):
- **WMAPE**: ~50-60%
- **MAE**: ~0.35 (transformado)
- **Overfitting**: 0.5%

### Target Pós-Melhorias:
- **WMAPE**: 35-45% (melhoria de 10-15pp)
- **MAE**: ~0.30-0.32
- **Overfitting**: <5%

### KPIs de Sucesso:
1. **WMAPE < 40%**: Objetivo principal
2. **Reduction ratio**: (Atual - Novo) / Atual > 20%
3. **Overfitting**: Manter <10%
4. **Execution time**: <30min total

---

## ⚡ CÓDIGO PRONTO PARA SPRINT 1

### Feature Selection Multi-Critério:
```python
def advanced_feature_selection(X_train, y_train, max_features=20):
    print("🔍 SELEÇÃO AVANÇADA DE FEATURES...")

    # 1. Remover alta correlação
    corr_matrix = X_train.corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    high_corr_features = [column for column in upper_tri.columns if any(upper_tri[column] > 0.95)]

    print(f"   Removendo {len(high_corr_features)} features altamente correlacionadas")
    X_filtered = X_train.drop(columns=high_corr_features)

    # 2. Feature importance individual
    feature_scores = []
    for feature in X_filtered.columns:
        X_single = X_filtered[[feature]]
        model = lgb.LGBMRegressor(n_estimators=50, random_state=42)
        scores = cross_val_score(model, X_single, y_train, cv=3, scoring='neg_mean_absolute_error')
        feature_scores.append((feature, -scores.mean()))

    # 3. Selecionar TOP features
    feature_scores.sort(key=lambda x: x[1])
    selected_features = [f[0] for f in feature_scores[:max_features]]

    print(f"   Selecionadas {len(selected_features)} features finais")
    return selected_features
```

### Capping Sazonal:
```python
def seasonal_capping(train_data, val_data):
    print("🎯 IMPLEMENTANDO CAPPING SAZONAL...")

    # Calcular fatores por categoria
    jan_factor = {}
    for cat in train_data['categoria'].unique():
        jan_data = train_data[(train_data['categoria']==cat) & (train_data['mes']==1)]
        other_data = train_data[(train_data['categoria']==cat) & (train_data['mes']!=1)]

        if len(jan_data) > 10 and len(other_data) > 10:
            jan_mean = jan_data['quantidade'].mean()
            other_mean = other_data['quantidade'].mean()
            jan_factor[cat] = jan_mean / other_mean if other_mean > 0 else 1.2
        else:
            jan_factor[cat] = 1.2  # Default

    # Aplicar caps adaptativos
    def apply_seasonal_cap(row, predictions):
        categoria = row['categoria']
        produto_cap = train_data[train_data['produto_id']==row['produto_id']]['quantidade'].quantile(0.95)
        seasonal_cap = produto_cap * jan_factor.get(categoria, 1.2)
        return min(predictions[row.name], seasonal_cap)

    return jan_factor
```

---

## 🎯 EXECUÇÃO IMEDIATA

**Enquanto o notebook 11 executa**, implemente:

1. **Feature Selection**: Reduzir 25→20 features mais informativas
2. **Seasonal Capping**: Substituir clipping atual por sazonal
3. **Quick Test**: Rodar pipeline com 1 trial para validar melhorias

**Próximo commit**: "Improve notebook 12: advanced feature selection + seasonal capping"