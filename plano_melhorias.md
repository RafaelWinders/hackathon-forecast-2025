# 📊 PLANO DE MELHORIAS - HACKATHON FORECAST 2025

## 📈 SITUAÇÃO ATUAL
- **WMAPE Atual**: 92.0% (Meta: <40%)
- **Problema Principal**: Subestimação sistemática (prevendo apenas 15.8% do volume real)
- **Pipeline**: 2 estágios (Classificação + Regressão)

## 🎯 MELHORIAS JÁ IMPLEMENTADAS

### ✅ 1. Threshold do Classificador (0.9 → 0.75)
- **Arquivo**: `11-MELHORADO-Treinamento-Modelo-Classificacao.ipynb`
- **Impacto**: Aumenta recall de 63.7% → ~70%
- **Status**: ✅ IMPLEMENTADO

### ✅ 2. Remoção da Transformação Log1p
- **Arquivo**: `12-V2-WMAPE-FOCUS-Regressao.ipynb`
- **Impacto**: Evita compressão excessiva dos valores altos
- **Status**: ✅ IMPLEMENTADO

### ✅ 3. Calibração Global ×3.5
- **Arquivo**: `12-V2-WMAPE-FOCUS-Regressao.ipynb`
- **Impacto**: Corrige subestimação sistemática
- **Status**: ✅ IMPLEMENTADO

### ✅ 4. Predição Mínima = 1.0
- **Arquivo**: `12-V2-WMAPE-FOCUS-Regressao.ipynb`
- **Impacto**: Evita predições muito baixas
- **Status**: ✅ IMPLEMENTADO

## 🚀 PRÓXIMOS PASSOS

### 📝 1. Criar Notebook de Teste Rápido
**Objetivo**: Validar impacto das melhorias
```python
# notebook: 13-TESTE-MELHORIAS.ipynb
# 1. Carregar modelos atualizados
# 2. Aplicar novo threshold (0.75)
# 3. Usar regressão sem log1p
# 4. Aplicar calibração ×3.5
# 5. Calcular novo WMAPE
```

### 🔧 2. Modelo Único de Regressão (Alternativa)
**Objetivo**: Eliminar erros multiplicativos do pipeline 2 estágios
```python
# notebook: 14-MODELO-UNICO.ipynb
# Treinar regressão direta (sem classificação)
# Target: quantidade (incluindo zeros)
# Loss: Tweedie ou Zero-Inflated
```

### 🎪 3. Ensemble com XGBoost/CatBoost
**Objetivo**: Combinar diferentes algoritmos
```python
# Adicionar ao notebook existente
# 1. XGBoost com objective='tweedie'
# 2. CatBoost com loss='Tweedie'
# 3. Média ponderada dos 3 modelos
```

## 📊 IMPACTO ESTIMADO DAS MELHORIAS

| Melhoria | WMAPE Antes | WMAPE Depois | Redução |
|----------|-------------|--------------|---------|
| Threshold 0.75 | 92.0% | ~85% | -7pp |
| Sem log1p | 85% | ~75% | -10pp |
| Calibração ×3.5 | 75% | ~55% | -20pp |
| Min = 1.0 | 55% | ~50% | -5pp |
| **TOTAL ESTIMADO** | **92%** | **~45-50%** | **-42pp** |

## 🎯 ESTRATÉGIAS ADICIONAIS SE NECESSÁRIO

### Plan B - Se ainda >50% WMAPE:
1. **Quantile Regression**: Prever percentis ao invés de média
2. **Two-Stage com XGBoost**: Trocar LightGBM por XGBoost
3. **Feature Selection**: Reduzir para top 15 features
4. **Stacking**: Usar predições como features

### Plan C - Abordagem Radical:
1. **Modelo por Categoria**: 7 modelos especializados
2. **Deep Learning**: LSTM para séries temporais
3. **Prophet**: Modelo de séries temporais do Facebook

## 📅 CRONOGRAMA

| Tarefa | Tempo Estimado | Prioridade |
|--------|---------------|------------|
| Teste das melhorias | 30 min | ALTA |
| Modelo único | 1h | MÉDIA |
| Ensemble XGBoost | 1h | BAIXA |
| Submissão final | 30 min | ALTA |

## 🔍 MÉTRICAS DE SUCESSO

- [ ] WMAPE < 50% na validação
- [ ] Overfitting < 10%
- [ ] Recall do classificador > 70%
- [ ] Viés do regressor < 20%

## 💡 INSIGHTS IMPORTANTES

1. **Subestimação é o maior problema**: Modelo está sendo muito conservador
2. **Log1p prejudica**: Comprime demais valores altos
3. **Threshold alto demais**: 0.9 é muito conservador, perder muitas vendas
4. **Calibração necessária**: Multiplicar por 3.5x corrige viés

## 🏁 COMANDO PARA RODAR NA VM

```bash
# Executar notebooks atualizados em sequência
jupyter nbconvert --execute notebooks_sub4/11-MELHORADO-*.ipynb
jupyter nbconvert --execute notebooks_sub4/12-V2-WMAPE-*.ipynb
jupyter nbconvert --execute notebooks_sub4/13-MELHORADO-Pipeline-*.ipynb

# Gerar submissão
python run_pipeline.py --threshold 0.75 --calibration 3.5 --min_pred 1.0
```

---
**Última atualização**: 2025-09-20
**Status**: 🟡 Em progresso - melhorias críticas implementadas