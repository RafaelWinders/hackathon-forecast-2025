# 🚀 GUIA DE EXECUÇÃO - SUBMISSÃO 3 VENCEDORA

## ⚠️ IMPORTANTE: ORDEM DE EXECUÇÃO OBRIGATÓRIA

**NUNCA pule etapas ou execute fora de ordem. Cada notebook depende dos resultados do anterior.**

---

## 📋 CHECKLIST PRÉ-EXECUÇÃO

### 1. Verificar Branch
```bash
git branch
# Deve mostrar: * submission3-refactor
```

### 2. Puxar Atualizações
```bash
git pull origin submission3-refactor
```

### 3. Instalar Dependências
```bash
pip install optuna  # Para otimização de hiperparâmetros
```

### 4. Verificar Estrutura de Pastas
```bash
ls data/submissao3/
# Se não existir:
mkdir -p data/submissao3
```

---

## 🎯 SEQUÊNCIA DE EXECUÇÃO CORRIGIDA (OBRIGATÓRIA)

### **ETAPA 1: Correção da Validação Temporal**
```bash
# Executar notebook 09
jupyter notebook notebooks/09-Divisao-Dados-Validacao-Temporal.ipynb
```

**🎯 Objetivo:** Corrigir data leakage na validação temporal
**📊 Outputs esperados:**
- `data/submissao3/train_data_CORRIGIDO.parquet`
- `data/submissao3/validation_data_CORRIGIDO.parquet`
- `data/submissao3/train_combinations.parquet`

**⏱️ Tempo estimado:** 15-20 minutos

---

### **ETAPA 2: Engenharia de Features Corrigidas**
```bash
# Executar notebook 10
jupyter notebook notebooks/10-Engenharia-Features-Avancada.ipynb
```

**🎯 Objetivo:** Criar features sem target leakage usando dados corrigidos
**📊 Outputs esperados:**
- `data/submissao3/train_features_CORRIGIDO.parquet`
- `data/submissao3/validation_features_CORRIGIDO.parquet`

**⏱️ Tempo estimado:** 25-35 minutos

**🔗 DEPENDÊNCIA:** Usa outputs da ETAPA 1

---

### **ETAPA 3: Otimização do Classificador**
```bash
# Executar notebook 11
jupyter notebook notebooks/11-Treinamento-Modelo-Classificacao.ipynb
```

**🎯 Objetivo:** Treinar classificador otimizado com Optuna
**📊 Outputs esperados:**
- `data/submissao3/lgbm_classifier_OTIMIZADO.pkl`
- `data/submissao3/best_threshold_classifier_OTIMIZADO.pkl`
- `data/submissao3/feature_importance_classifier_OTIMIZADO.parquet`

**⏱️ Tempo estimado:** 30-45 minutos (100 trials Optuna)

**🔗 DEPENDÊNCIA:** Usa outputs da ETAPA 2

---

### **ETAPA 4: Otimização do Regressor**
```bash
# Executar notebook 12
jupyter notebook notebooks/12-Treinamento-Modelo-Regressao-Vendas.ipynb
```

**🎯 Objetivo:** Treinar regressor otimizado com log transform + Optuna
**📊 Outputs esperados:**
- `data/submissao3/lgbm_regressor_OTIMIZADO.pkl`
- `data/submissao3/regressor_transform_info.pkl`
- `data/submissao3/feature_importance_regressor_OTIMIZADO.parquet`

**⏱️ Tempo estimado:** 25-35 minutos (80 trials Optuna)

**🔗 DEPENDÊNCIA:** Usa outputs da ETAPA 2

---

### **ETAPA 5: Re-otimização do Threshold**
```bash
# Executar notebook 11b
jupyter notebook notebooks/11b-Otimizacao-Threshold-WMAPE.ipynb
```

**🎯 Objetivo:** Otimizar threshold usando modelos otimizados
**📊 Outputs esperados:**
- `data/submissao3/best_threshold_OTIMIZADO.pkl`
- `data/submissao3/threshold_optimization_results.parquet`

**⏱️ Tempo estimado:** 20-30 minutos

**🔗 DEPENDÊNCIA:** Usa outputs das ETAPAS 2, 3 e 4

---

### **ETAPA 6: Pipeline Autoregressivo Final** 🏆
```bash
# Executar notebook 13
jupyter notebook notebooks/13-Pipeline-Final-Dois-Estagios.ipynb
```

**🎯 Objetivo:** Gerar submissão final usando pipeline autoregressivo
**📊 Output final:**
- `submissions/submission_3_autoregressivo.parquet` ⭐

**⏱️ Tempo estimado:** 45-60 minutos (loop de 5 semanas)

**🔗 DEPENDÊNCIA:** Usa outputs de TODAS as etapas anteriores

---

## 📊 SINAIS DE SUCESSO ESPERADOS

### ✅ Etapa 1 (09)
- Taxa de vendas treino e validação similares (~11%)
- Combinações da validação = combinações do treino
- Mensagem: "✅ Todas as combinações da validação existem no treino"

### ✅ Etapa 2 (10)
- Shape train_features: ~50M registros, ~54 colunas
- Shape validation_features: ~5M registros, ~54 colunas
- Mensagem: "✅ Features criadas SEM TARGET LEAKAGE"

### ✅ Etapa 3 (11)
- AUC-ROC ≥ 0.85 (esperado: 0.87-0.92)
- F1-Score ≥ 0.60 (esperado: 0.65-0.75)
- Overfitting controlado (diferença AUC < 0.05)

### ✅ Etapa 4 (12)
- WMAPE ≤ 50% (esperado: 35-45%)
- RMSE significativamente menor que versão anterior
- Redução de variância > 30% com log transform

### ✅ Etapa 5 (11b)
- WMAPE ≤ 40% (esperado: 30-35%)
- Taxa de previsões positivas: 4-8%
- Threshold mais baixo que versão anterior

### ✅ Etapa 6 (13) 🎯
- **Taxa de previsões positivas: 4-8%** (vs 0.8% anterior)
- **TODAS as 5 semanas têm previsões > 0**
- **WMAPE final < 30%**
- **Arquivo de submissão gerado sem erros**

---

## 🚨 TROUBLESHOOTING

### Erro: "train_data.parquet not found" (Etapa 2)
**Causa:** Etapa 1 não foi executada
**Solução:** Execute notebook 09 primeiro

### Erro: "Classificador otimizado não encontrado" (Etapa 5)
**Causa:** Etapas 3 ou 4 não foram executadas
**Solução:** Execute as etapas na ordem

### Erro: "Features não encontradas" (Etapas 3,4,5,6)
**Causa:** Etapa 2 não foi executada completamente
**Solução:** Execute notebook 10 completamente

### Erro: "Memória insuficiente"
**Solução:**
```python
import gc
gc.collect()
```
Ou reiniciar kernel do Jupyter

### Otimização Optuna muito lenta
**Solução:** Reduzir trials:
- Etapa 3: 50 trials (em vez de 100)
- Etapa 4: 40 trials (em vez de 80)

---

## 🎯 RESULTADOS FINAIS ESPERADOS

### Submissão 3 vs Anterior:
- **Taxa de previsões positivas:** 4-8% (vs 0.8%)
- **WMAPE:** <30% (vs >50%)
- **Previsões por semana:** Todas > 0 (vs algumas = 0)
- **Realismo:** Muito superior

### Arquivo Final:
- **Localização:** `submissions/submission_3_autoregressivo.parquet`
- **Tamanho:** ~2MB
- **Registros:** ~600,000 (120k combinações × 5 semanas)
- **Taxa positiva:** 4-8%

---

## 🚀 VALIDAÇÃO FINAL

Após Etapa 6:
```python
import pandas as pd
sub = pd.read_parquet('submissions/submission_3_autoregressivo.parquet')
print(f"Shape: {sub.shape}")
print(f"Semanas: {sub['semana'].nunique()}")
print(f"Taxa positiva: {(sub['quantidade'] > 0).mean()*100:.1f}%")
print(f"Total previsto: {sub['quantidade'].sum():,.0f}")
```

**✅ Sucesso se:**
- Shape: (~600000, 4)
- Semanas: 5
- Taxa positiva: 4.0-8.0%
- Total previsto: 800,000-2,000,000

---

## ⏱️ TEMPO TOTAL: 2.5-3.5 horas

**🏆 SEQUÊNCIA FINAL CONFIRMADA:** `09 → 10 → 11 → 12 → 11b → 13`

**🤖 Rafael, esta será sua submissão vencedora! Execute uma etapa por vez com paciência! 🚀**