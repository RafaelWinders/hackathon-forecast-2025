# Requirements para Notebooks Melhorados

## Dependências Principais

Os notebooks melhorados foram projetados para funcionar com as bibliotecas padrão disponíveis na maioria dos ambientes Python.

### Bibliotecas Obrigatórias:
```bash
pip install pandas numpy lightgbm scikit-learn matplotlib seaborn optuna
```

### Bibliotecas Opcionais (para funcionalidades avançadas):
```bash
pip install category_encoders  # Para target encoding avançado
pip install scipy  # Para otimizações matemáticas avançadas
```

## Notebooks Corrigidos

Os seguintes notebooks foram corrigidos para não depender de bibliotecas externas opcionais:

1. **11-MELHORADO-Treinamento-Modelo-Classificacao.ipynb**
   - ✅ Implementação própria de SimpleTargetEncoder
   - ✅ Remove dependência de category_encoders

2. **12-MELHORADO-Treinamento-Modelo-Regressao-Vendas.ipynb**
   - ✅ Remove dependências desnecessárias
   - ✅ Funciona apenas com bibliotecas padrão

3. **12b-MELHORADO-Otimizacao-Threshold-WMAPE.ipynb**
   - ✅ Remove dependência de category_encoders
   - ✅ Mantém todas as funcionalidades de otimização

4. **13-MELHORADO-Pipeline-Final-Dois-Estagios.ipynb**
   - ✅ Compatível com implementações simplificadas
   - ✅ Funciona mesmo sem bibliotecas opcionais

## Fallbacks Implementados

### Target Encoding
Se `category_encoders` não estiver disponível, os notebooks usam `SimpleTargetEncoder`:
- Implementação própria com suavização
- Funcionalmente equivalente para a maioria dos casos
- Sem dependências externas

### Otimização Avançada
Se bibliotecas de otimização avançada não estiverem disponíveis:
- Fallback para grid search simples
- Optuna ainda disponível para otimização bayesiana
- Funcionalidade core mantida

## Como Executar

1. **Ambiente Mínimo:**
   ```bash
   pip install pandas numpy lightgbm scikit-learn matplotlib seaborn optuna
   ```

2. **Ambiente Completo (recomendado):**
   ```bash
   pip install pandas numpy lightgbm scikit-learn matplotlib seaborn optuna scipy
   ```

3. **Verificar instalação:**
   ```python
   import pandas as pd
   import numpy as np
   import lightgbm as lgb
   import optuna
   print("✅ Todas as dependências principais instaladas!")
   ```

## Resolução de Problemas

### Erro: ModuleNotFoundError: No module named 'category_encoders'
- **Solução:** Os notebooks melhorados já implementam um encoder próprio
- **Alternativa:** `pip install category_encoders` se quiser a versão completa

### Erro: Problemas com matplotlib/seaborn
- **Solução:** `pip install matplotlib seaborn`
- **Alternativa:** Comentar as linhas de visualização se necessário

### Erro: LightGBM não instalado
- **Solução:** `pip install lightgbm`
- **Windows:** Pode precisar de Visual C++ redistributable

## Melhorias Implementadas

### Compatibilidade
- ✅ Reduzidas dependências externas
- ✅ Fallbacks para bibliotecas opcionais
- ✅ Implementações próprias quando necessário

### Performance
- ✅ Mantida toda funcionalidade core
- ✅ Otimizações preservadas
- ✅ Ensemble models funcionais

### Robustez
- ✅ Verificações de disponibilidade
- ✅ Mensagens de erro informativas
- ✅ Alternativas automáticas

Os notebooks melhorados mantêm toda a funcionalidade anti-overfitting e otimização de WMAPE, mas agora são mais robustos e fáceis de executar em diferentes ambientes.