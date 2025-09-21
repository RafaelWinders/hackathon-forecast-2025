# Análise Comparativa - Versão Atualizada vs Anterior

## Resumo Executivo

Análise dos notebooks atualizados (09-13) mostra **melhorias significativas** mas ainda abaixo da meta de WMAPE < 40%.

### Métricas Principais
| Métrica | Versão Anterior | Versão Atual | Melhoria |
|---------|----------------|--------------|----------|
| **WMAPE** | 91.3% | **77.2%** | ✅ -14.1pp |
| **AUC Classificador** | 0.872 | **0.873** | ✅ +0.001 |
| **F1 Classificador** | 0.788 | **0.791** | ✅ +0.003 |
| **Overfitting MAE** | +60% | **-27%** | ✅ Eliminado |

## Melhorias Identificadas

### ✅ Classificador (Notebook 11)
1. **Target Encoding Otimizado** - Groupby ao invés de loops (100x mais rápido)
2. **Features Expandidas** - 26 features (vs 17 anteriores)
3. **Regularização Equilibrada** - L1+L2: 1.8 (era 40+)
4. **Validação Temporal** - 3 folds com AUC estável (0.994 ± 0.0001)
5. **Threshold Otimizado** - 0.75 para WMAPE (era 0.90)

### ✅ Regressor (Notebook 12)
1. **Voltou para log1p** - Transformação necessária para vendas altas
2. **Feature Engineering V2** - 31 features focadas em WMAPE
3. **Calibração Moderada** - ×1.5 (era ×3.5 que era muito agressiva)
4. **Post-processing V4** - Correção suave por categoria (±10% max)
5. **Overfitting Controlado** - MAE validação temporal: 0.232 ± 0.000

### ✅ Pipeline (Notebook 13)
1. **Compatibilidade de Features** - Ajuste automático 26→31 features
2. **Transformação Consistente** - log1p no regressor V2
3. **Visualizações Melhoradas** - Análise temporal e por faixa
4. **Metadados Completos** - Salvamento de toda configuração

## Problemas Persistentes

### ❌ WMAPE Ainda Alto (77.2%)
**Causa Principal**: Subestimação sistemática das quantidades
- Modelo prediz média de 7.43 quando real é 6.47 (+14.9% viés)
- Mas WMAPE mostra que erros absolutos ainda são grandes
- Calibração ×1.5 ajudou mas não foi suficiente

### ❌ Pipeline de 2 Estágios
**Problema**: Erros se propagam entre estágios
- Classificador perde 31% das vendas (recall 0.69)
- Regressor tem que compensar com valores maiores
- Resultado: distribuição distorcida

## Otimizações Recomendadas

### 1. **Modelo Único Direto** (Prioridade Alta)
```python
# Ao invés de classificação + regressão
# Treinar modelo único para predizer quantidade diretamente
model = lgb.LGBMRegressor(
    objective='regression_l1',  # ou custom WMAPE
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=127,
    min_child_samples=100
)
model.fit(X, y, sample_weight=np.sqrt(y+1))  # Peso por importância WMAPE
```

### 2. **Loss Function Customizada WMAPE**
```python
def wmape_objective(y_true, y_pred):
    residual = y_true - y_pred
    weight = np.abs(y_true) + 1
    grad = -weight * np.sign(residual)
    hess = weight
    return grad, hess
```

### 3. **Calibração por Percentil**
```python
# Ao invés de calibração global
# Calibrar por faixas de predição
def calibrate_by_percentile(pred, y_train):
    percentiles = [0, 25, 50, 75, 90, 100]
    calibration = {}
    for i in range(len(percentiles)-1):
        mask = (pred >= np.percentile(pred, percentiles[i])) & \
               (pred < np.percentile(pred, percentiles[i+1]))
        if mask.sum() > 0:
            factor = y_train[mask].mean() / pred[mask].mean()
            calibration[i] = np.clip(factor, 0.5, 2.0)
    return calibration
```

### 4. **Features Críticas Faltando**
- **Vendas futuras conhecidas**: Se há informação de promoções/eventos futuros
- **Stock/Disponibilidade**: Limitações físicas de venda
- **Competidores**: Preços relativos no mercado
- **Tendências macro**: Indicadores econômicos

### 5. **Ensemble com Modelos Diferentes**
```python
# Combinar LightGBM + XGBoost + CatBoost
models = {
    'lgb': lgb.LGBMRegressor(**params_lgb),
    'xgb': xgb.XGBRegressor(**params_xgb),
    'cat': cat.CatBoostRegressor(**params_cat)
}

# Treinar cada um e fazer média ponderada
predictions = []
weights = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    wmape = calculate_wmape(y_val, pred)
    predictions.append(pred)
    weights.append(1/wmape)  # Peso inverso ao erro

# Ensemble final
weights = np.array(weights) / sum(weights)
final_pred = np.average(predictions, axis=0, weights=weights)
```

## Análise de Viabilidade

### Modelo Único vs Pipeline 2 Estágios

**Vantagens do Modelo Único:**
- Sem propagação de erros
- Otimização direta do objetivo
- Mais simples de calibrar
- Menor complexidade

**Teste Rápido Recomendado:**
```python
# Baseline simples para comparar
from sklearn.ensemble import RandomForestRegressor

# Todos os dados (sem filtrar vendeu=1)
X_all = train_features.drop(['vendeu', 'quantidade'], axis=1)
y_all = train_features['quantidade']  # Zeros incluídos

# Modelo simples
rf = RandomForestRegressor(n_estimators=100, max_depth=10)
rf.fit(X_all, y_all)
pred = rf.predict(X_val_all)

wmape_baseline = calculate_wmape(y_val_all, pred)
print(f'WMAPE Baseline Modelo Único: {wmape_baseline:.1f}%')
```

## Conclusão

### Progresso Alcançado ✅
- WMAPE reduziu de 91.3% → 77.2% (-14pp)
- Overfitting completamente eliminado
- Pipeline mais robusto e bem documentado

### Gaps Remanescentes ❌
- WMAPE ainda 2x acima da meta (77% vs <40%)
- Pipeline 2 estágios adiciona complexidade desnecessária
- Calibração ainda não optimal

### Recomendação Final
**Testar abordagem de modelo único** antes de continuar otimizando o pipeline atual. A complexidade do pipeline 2 estágios pode estar limitando a performance.

## Quick Wins Imediatos

1. **Aumentar calibração** para ×2.0 (testar incrementalmente)
2. **Reduzir threshold** para 0.60 (mais recall no classificador)
3. **Adicionar peso sqrt(y+1)** no treinamento
4. **Testar sem cap/clipping** no post-processing
5. **Cross-validation com mais folds** (5 ao invés de 3)