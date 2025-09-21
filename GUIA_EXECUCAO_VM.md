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

### 2. Instalar Dependências (se necessário)
```bash
pip install optuna  # Para otimização de hiperparâmetros
```

### 3. Verificar Estrutura de Pastas
```bash
ls data/submissao3/
# Deve existir a pasta, se não:
mkdir -p data/submissao3
```

---

## 🎯 SEQUÊNCIA DE EXECUÇÃO (OBRIGATÓRIA)

### **ETAPA 1: Correção da Validação Temporal**
```bash
# Executar notebook 09 (renomeado)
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

---

### **ETAPA 3: Otimização do Classificador**
```bash
# Executar notebook 11c
jupyter notebook notebooks/11c-Treinamento-Classificacao-Avancado.ipynb
```

**🎯 Objetivo:** Treinar classificador otimizado com Optuna
**📊 Outputs esperados:**
- `data/submissao3/lgbm_classifier_OTIMIZADO.pkl`
- `data/submissao3/best_threshold_classifier_OTIMIZADO.pkl`
- `data/submissao3/feature_importance_classifier_OTIMIZADO.parquet`

**⏱️ Tempo estimado:** 30-45 minutos (100 trials Optuna)

---

### **ETAPA 3: Otimização do Regressor**
```bash
# Executar notebook 12b
jupyter notebook notebooks/12b-Treinamento-Regressao-Avancado.ipynb
```

**🎯 Objetivo:** Treinar regressor otimizado com log transform + Optuna
**📊 Outputs esperados:**
- `data/submissao3/lgbm_regressor_OTIMIZADO.pkl`
- `data/submissao3/regressor_transform_info.pkl`
- `data/submissao3/feature_importance_regressor_OTIMIZADO.parquet`

**⏱️ Tempo estimado:** 25-35 minutos (80 trials Optuna)

---

### **ETAPA 4: Re-otimização do Threshold**
```bash
# Executar notebook 11d
jupyter notebook notebooks/11d-Otimizacao-Threshold-WMAPE-Final.ipynb
```

**🎯 Objetivo:** Otimizar threshold usando modelos otimizados
**📊 Outputs esperados:**
- `data/submissao3/best_threshold_OTIMIZADO.pkl`
- `data/submissao3/threshold_optimization_results.parquet`

**⏱️ Tempo estimado:** 20-30 minutos

---

### **ETAPA 5: Pipeline Autoregressivo Final** 🏆
```bash
# Executar notebook 13b
jupyter notebook notebooks/13b-Pipeline-Final-Autoregressivo.ipynb
```

**🎯 Objetivo:** Gerar submissão final usando pipeline autoregressivo
**📊 Output final:**
- `submissions/submission_3_autoregressivo.parquet` ⭐

**⏱️ Tempo estimado:** 45-60 minutos (loop de 5 semanas)

---

## 📊 SINAIS DE SUCESSO ESPERADOS

### ✅ Etapa 1 (09b)
- Taxa de vendas treino e validação similares (~11%)
- Combinações da validação = combinações do treino
- Mensagem: "✅ Todas as combinações da validação existem no treino"

### ✅ Etapa 2 (11c)
- AUC-ROC ≥ 0.85 (esperado: 0.87-0.92)
- F1-Score ≥ 0.60 (esperado: 0.65-0.75)
- Overfitting controlado (diferença AUC < 0.05)

### ✅ Etapa 3 (12b)
- WMAPE ≤ 50% (esperado: 35-45%)
- RMSE significativamente menor que versão anterior
- Redução de variância > 30% com log transform

### ✅ Etapa 4 (11d)
- WMAPE ≤ 40% (esperado: 30-35%)
- Taxa de previsões positivas: 4-8%
- Threshold mais baixo que versão anterior

### ✅ Etapa 5 (13b) 🎯
- **Taxa de previsões positivas: 4-8%** (vs 0.8% anterior)
- **TODAS as 5 semanas têm previsões > 0**
- **WMAPE final < 30%**
- **Arquivo de submissão gerado sem erros**

---

## 🚨 TROUBLESHOOTING

### Erro: "Classificador otimizado não encontrado"
**Solução:** Execute as etapas na ordem. Cada notebook depende do anterior.

### Erro: "Features não encontradas"
**Solução:** Certifique-se que a Etapa 1 (09b) foi executada completamente.

### Erro: "Memória insuficiente"
**Solução:**
```python
import gc
gc.collect()
```
Ou reiniciar o kernel do Jupyter.

### Otimização Optuna muito lenta
**Solução:** Reduza o número de trials:
- Classificador: 50 trials (em vez de 100)
- Regressor: 40 trials (em vez de 80)

---

## 🎯 RESULTADOS FINAIS ESPERADOS

### Submissão 3 vs Submissão Anterior:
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

## 💾 BACKUP DE SEGURANÇA

Antes de cada etapa importante:
```bash
# Fazer backup dos dados
cp -r data/submissao3 data/submissao3_backup_$(date +%Y%m%d_%H%M)
```

---

## 🚀 COMANDO FINAL PARA VALIDAÇÃO

Após a Etapa 5, valide o arquivo:
```python
import pandas as pd
sub = pd.read_parquet('submissions/submission_3_autoregressivo.parquet')
print(f"Shape: {sub.shape}")
print(f"Semanas: {sub['semana'].nunique()}")
print(f"Taxa positiva: {(sub['quantidade'] > 0).mean()*100:.1f}%")
print(f"Total previsto: {sub['quantidade'].sum():,.0f}")
```

**Resultado esperado:**
```
Shape: (~600000, 4)
Semanas: 5
Taxa positiva: 4.0-8.0%
Total previsto: 800,000-2,000,000
```

---

## ⏱️ TEMPO TOTAL ESTIMADO: 2.5-3.5 horas

**🏆 SUCESSO = Arquivo `submission_3_autoregressivo.parquet` gerado com métricas dentro do esperado!**

**🤖 Rafael, execute com calma, uma etapa por vez. Esta será sua submissão vencedora! 🚀**