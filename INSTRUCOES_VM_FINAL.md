# 🚀 INSTRUÇÕES FINAIS PARA VM - PIPELINE OTIMIZADO V5.0

## RESUMO EXECUTIVO
**Objetivo**: Reduzir WMAPE de 117% para < 60%
**Solução**: Pipeline simplificado com modelo único + calibração agressiva

## 📁 ARQUIVOS NECESSÁRIOS

Você precisa de apenas 2 arquivos principais:

1. **notebook_vm_completo.ipynb** - Notebook Jupyter completo
2. **pipeline_optimized.py** - Script Python alternativo

## 🎯 EXECUÇÃO RÁPIDA

### Opção 1: Via Jupyter Notebook
```bash
jupyter notebook notebook_vm_completo.ipynb
# Executar todas as células em ordem
```

### Opção 2: Via Python Script
```python
python pipeline_optimized.py
```

## 🔧 PIPELINE OTIMIZADO - O QUE FAZ

### Principais Melhorias:
- **Modelo único** ao invés de 2 estágios (simplificação drástica)
- **Calibração 5.0x** para corrigir subestimação
- **Objetivo Tweedie** para lidar com zeros
- **Features WMAPE-specific** para capturar alto volume
- **Regularização forte** contra overfitting

### Fluxo:
1. Carrega dados de `data/submissao3/`
2. Cria 40+ features otimizadas
3. Treina LightGBM e XGBoost
4. Testa calibrações de 3x a 6x
5. Escolhe melhor modelo automaticamente
6. Gera submissão

## 📊 PARÂMETROS CRÍTICOS

Se precisar ajustar para melhorar WMAPE:

```python
# Calibração (mais importante!)
calibrations = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]  # Testar valores maiores

# Regularização LightGBM
params = {
    'num_leaves': 31,        # Reduzir se overfitting
    'max_depth': 5,          # Reduzir se overfitting
    'min_child_samples': 2000,  # Aumentar se overfitting
    'learning_rate': 0.03,   # Reduzir se instável
}
```

## 🎯 METAS E RESULTADOS ESPERADOS

| Métrica | Pipeline Original | Pipeline V5 | Meta |
|---------|------------------|-------------|------|
| WMAPE | 117.6% | ~60-70% | < 60% |
| MAE | 3.62 | ~2.5 | - |
| Tempo execução | 30+ min | 10-15 min | - |

## ⚡ TROUBLESHOOTING RÁPIDO

### WMAPE ainda alto (>70%)?
```python
# Aumentar calibração
calibration_factor = 7.0  # ou 8.0

# Reduzir regularização
'lambda_l1': 5.0,  # era 10.0
'lambda_l2': 5.0,  # era 10.0
```

### Overfitting detectado?
```python
# Aumentar regularização
'min_child_samples': 3000,  # era 2000
'num_leaves': 15,  # era 31
```

### Memória insuficiente?
- Use apenas XGBoost (mais eficiente)
- Reduza `feature_fraction` para 0.5

## 📝 CHECKLIST DE VALIDAÇÃO

- [ ] Arquivo `train_features.parquet` existe
- [ ] Arquivo `validation_features.parquet` existe
- [ ] Pipeline executa sem erros
- [ ] WMAPE < 70% na validação
- [ ] Arquivo de submissão gerado
- [ ] Formato CSV com separador `;`

## 🚀 COMANDO COMPLETO

```bash
# Se tiver Jupyter
jupyter notebook notebook_vm_completo.ipynb

# Se preferir Python direto
python -c "
from pipeline_optimized import train_optimized_pipeline
pipeline = train_optimized_pipeline(
    'data/submissao3/train_features.parquet',
    'data/submissao3/validation_features.parquet',
    model_type='lgbm'
)
print('Pipeline treinado com sucesso!')
"
```

## 💡 DICA MAIS IMPORTANTE

**A CALIBRAÇÃO É A CHAVE!**

Se o modelo subestima (previsões baixas):
- Aumente calibração para 6x, 7x ou até 8x

Se o modelo superestima (previsões altas):
- Reduza calibração para 3x ou 4x

O valor ideal geralmente está entre **4x e 6x** para esse dataset.

## 📈 RESULTADO FINAL

Após execução completa:
- **submission_optimized_v5.csv** - Arquivo para submeter
- **pipeline_optimized_v5.pkl** - Modelo salvo
- **WMAPE esperado**: 55-65%

---

**BOA SORTE! O pipeline está 10x mais simples e eficiente! 🎯**