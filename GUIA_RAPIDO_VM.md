# 🚀 GUIA RÁPIDO DE EXECUÇÃO NA VM

## Arquivos Necessários

### 1. Notebook Principal
- **`notebook_vm_completo.ipynb`** - Execute este notebook

### 2. Dados (já devem estar na pasta data/submissao3/)
- `train_features.parquet` (gerado pelo notebook 10)
- `validation_features.parquet` (gerado pelo notebook 10)

## Execução Passo a Passo

### 1. Abrir Jupyter Notebook
```bash
cd hackathon-forecast-2025
jupyter notebook notebook_vm_completo.ipynb
```

### 2. Executar Todas as Células
- **Kernel → Restart & Run All**
- Ou executar célula por célula

### 3. O Notebook Faz Automaticamente:
1. Carrega dados de `data/submissao3/`
2. Cria 40+ features otimizadas para WMAPE
3. Treina LightGBM com calibrações 3x, 4x, 5x, 6x
4. Treina XGBoost com melhor calibração
5. Escolhe melhor modelo
6. Salva modelo e gera função de submissão

## ⚠️ Se o WMAPE ainda estiver alto (>60%)

### Ajuste Rápido na Célula 3:
```python
# Mudar de:
calibrations = [3.0, 4.0, 5.0, 6.0]

# Para:
calibrations = [5.0, 6.0, 7.0, 8.0]
```

## Resultado Esperado

- **WMAPE**: ~55-65%
- **Tempo execução**: ~10-15 minutos
- **Arquivos gerados**:
  - `data/submissao3/pipeline_optimized_v5.pkl`
  - Função `generate_submission()` pronta para uso

## Problemas Comuns

### Erro "FileNotFoundError"
- Certifique-se que os arquivos estão em `data/submissao3/`
- Se necessário, ajuste os caminhos no notebook

### Memória Insuficiente
- Use apenas XGBoost (célula 4)
- Pule LightGBM (célula 3)

### WMAPE muito alto
- Aumente calibração para 7x ou 8x
- Ajuste na célula onde define `calibration_factor`

## 💡 Dica Principal

**A calibração é TUDO!** Se o modelo subestima, aumente a calibração.

---

✅ Pronto para executar!