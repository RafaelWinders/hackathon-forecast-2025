# Plano de Melhorias - Submissão 3 Refinada

## Diagnóstico Atual

### Métricas Atuais
- **Classificador**: AUC ~1.0 (overfitting extremo mesmo após correção)
- **Regressor**: MAE ~4.0, WMAPE ~61.8%
- **Overfitting**: Gap significativo treino/validação em ambos modelos

### Problemas Identificados

1. **Overfitting Severo no Classificador**
   - Mesmo removendo `semanas_sem_venda_consecutivas`, ainda há vazamento sutil
   - Modelo muito complexo para o padrão de dados

2. **Regressor com Features Inúteis**
   - `semanas_sem_venda_consecutivas` sempre = 0 quando vendeu = 1
   - Desperdiçando capacidade do modelo

3. **Capping Muito Agressivo**
   - Limite de 56 unidades pode subestimar picos legítimos em Janeiro
   - Modelo "aprendeu" que vendas altas são impossíveis

4. **Regularização Insuficiente**
   - Lambda L1/L2 até 20 não está sendo suficiente
   - Modelos ainda muito complexos

## Plano de Ação Detalhado

### FASE 1: Combater Overfitting Agressivamente

#### 1.1 Classificador (Notebook 11)
```python
# Novo espaço de busca ULTRA-CONSERVADOR
params_space = {
    'num_leaves': (10, 31),      # Era 20-80, agora MUITO menor
    'max_depth': (3, 5),          # Era 5-10, agora mais raso
    'min_child_samples': (100, 500),  # Era 50-250, agora MUITO maior
    'lambda_l1': (10.0, 100.0),  # Era 0.1-20, agora MUITO maior
    'lambda_l2': (10.0, 100.0),  # Era 0.1-20, agora MUITO maior
    'feature_fraction': (0.3, 0.7),  # Era 0.4-1.0, agora mais restritivo
    'bagging_fraction': (0.3, 0.7),  # Era 0.4-1.0, agora mais restritivo
}
```

#### 1.2 Feature Selection Agressiva
- Usar apenas TOP 20 features mais importantes
- Remover features com correlação > 0.95 entre si
- Focar em features verdadeiramente preditivas

### FASE 2: Refinar Tratamento de Anomalias

#### 2.1 Capping Adaptativo por Produto
```python
def capping_adaptativo(df):
    """
    Em vez de cap global, usar cap por produto baseado em:
    - P95 do produto específico
    - Se não houver dados suficientes, usar P95 da categoria
    - Preservar proporção para Janeiro (multiplicar por 1.2)
    """
    caps_produto = df.groupby('produto_id')['quantity'].quantile(0.95)
    caps_categoria = df.groupby('categoria')['quantity'].quantile(0.95)

    # Janeiro historicamente tem 20% mais vendas
    caps_janeiro = caps_produto * 1.2

    return caps_janeiro
```

### FASE 3: Otimizar Regressor

#### 3.1 Remover Features Inúteis
- Excluir `semanas_sem_venda_consecutivas` (sempre 0)
- Excluir outras features constantes no contexto de vendeu=1

#### 3.2 Implementar Quantile Regression
```python
# Prever mediana (mais robusto que média)
params_quantile = {
    'objective': 'quantile',
    'alpha': 0.5,  # Mediana
    'metric': 'quantile',
}

# Ou ensemble de quantis
quantiles = [0.3, 0.5, 0.7]
predictions = weighted_average(q_predictions)
```

### FASE 4: Validação Cruzada Temporal

#### 4.1 TimeSeriesSplit Personalizado
```python
# Validar em múltiplas janelas temporais
# Para simular melhor Janeiro/2023
splits = [
    ('Jan-Out', 'Nov'),     # Treina 10 meses, valida 1
    ('Jan-Set', 'Out-Nov'), # Treina 9 meses, valida 2
    ('Jan-Ago', 'Set-Dez'), # Treina 8 meses, valida 4
]
```

### FASE 5: Ensemble e Pós-Processamento

#### 5.1 Ensemble de Modelos
```python
# Combinar modelos com diferentes regularizações
models = [
    modelo_super_regularizado,  # L1/L2 = 100
    modelo_regularizado,         # L1/L2 = 50
    modelo_baseline             # L1/L2 = 20
]
predictions = weighted_voting(models, weights=[0.5, 0.3, 0.2])
```

#### 5.2 Correção de Viés Temporal
```python
# Janeiro tem padrão diferente
def ajuste_janeiro(pred, produto_id):
    # Fator sazonal baseado em produtos similares
    fator_sazonal = calcular_sazonalidade(produto_id)
    return pred * fator_sazonal
```

## Implementação Prioritária

### Ordem de Execução:

1. **URGENTE**: Regularização extrema no classificador
   - Reduzir complexidade drasticamente
   - Target: AUC realista de 0.85-0.90

2. **CRÍTICO**: Feature selection no regressor
   - Remover features inúteis/constantes
   - Usar apenas features com variância > 0

3. **IMPORTANTE**: Capping adaptativo
   - Por produto/categoria, não global
   - Preservar capacidade de prever picos

4. **DESEJÁVEL**: Quantile regression
   - Mais robusto para WMAPE
   - Menos sensível a outliers

## Métricas Esperadas Após Melhorias

- **Classificador**: AUC 0.85-0.90 (realista)
- **Regressor**: MAE ~3.5-4.0
- **WMAPE Final**: 45-55% (melhoria de ~10-15%)
- **Overfitting**: < 15% de gap treino/validação

## Riscos e Mitigações

| Risco | Probabilidade | Impacto | Mitigação |
|-------|--------------|---------|-----------|
| Modelo muito simples | Média | Alto | Validação cruzada rigorosa |
| Perder padrões sazonais | Alta | Muito Alto | Features de calendário + ajuste Janeiro |
| Underfit após regularização | Média | Médio | Ensemble com diferentes níveis |
| Tempo de execução | Baixa | Baixo | Código já otimizado |

## Próximos Passos

1. Implementar regularização extrema (Notebook 11)
2. Limpar features do regressor (Notebook 12)
3. Ajustar capping adaptativo (Notebook 09)
4. Testar pipeline completo
5. Submeter e avaliar no leaderboard