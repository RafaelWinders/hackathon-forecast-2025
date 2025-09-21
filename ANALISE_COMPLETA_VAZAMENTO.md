# Análise Completa do Vazamento de Dados - Pipeline Hackathon

## Resumo Executivo

**PROBLEMA PRINCIPAL**: O WMAPE está mostrando 0.0% devido a múltiplos vazamentos de dados introduzidos nos notebooks 09 e 10, que geram os arquivos usados no notebook final.

## 1. Cadeia de Processamento de Dados

```
Notebook 09 (Divisão de Dados)
    ↓
    train_data_CORRIGIDO.parquet
    validation_data_CORRIGIDO.parquet
    ↓
Notebook 10 (Engenharia de Features)
    ↓
    train_features.parquet ← VAZAMENTOS AQUI!
    validation_features.parquet ← VAZAMENTOS AQUI!
    ↓
notebook_vm_completo.ipynb (Pipeline Final)
    ↓
    WMAPE = 0.0% (devido aos vazamentos)
```

## 2. Vazamentos Identificados

### 2.1. Notebook 10 - Features de Rolling Window (Linha 10)

**PROBLEMA CRÍTICO**: Apesar do comentário dizendo "SEM leakage", o código ainda cria `quantidade_max_4w` e `quantidade_min_4w`:

```python
def criar_features_rolling_window(df):
    """
    Cria features de janela móvel SEM data leakage.
    Usa quantidade_lag_1 como base para evitar que a semana atual influencie.
    """
    print('   📊 Criando features de rolling window (SEM leakage)...')

    gb_cols = ['pdv_id', 'produto_id']

    # CORREÇÃO CRÍTICA: Usar lag_1 como base
    gb_quantidade_lag1 = df.groupby(gb_cols)['quantidade_lag_1']

    # Rolling features baseadas em dados do passado
    rolling_window = gb_quantidade_lag1.rolling(window=4, min_periods=1)

    df['quantidade_media_4w'] = rolling_window.mean()...
    df['quantidade_std_4w'] = rolling_window.std()...
    df['quantidade_max_4w'] = rolling_window.max()...  # ❌ AINDA CRIA MAX!
    df['quantidade_min_4w'] = rolling_window.min()...  # ❌ AINDA CRIA MIN!
```

**IMPACTO**:
- `quantidade_max_4w` aparece como a feature mais importante no modelo (importance: 1,265,273,807)
- Mesmo usando `lag_1` como base, o max das últimas 4 semanas pode incluir informação da semana atual se a janela não for configurada corretamente

### 2.2. Target Encoding (Linhas 16-17)

**PROBLEMA**: Target encoding está sendo criado e aplicado nos dados:

```python
def criar_mapas_target_encoding(df_treino):
    """
    Cria mapas de target encoding usando APENAS dados de treino.
    """
    ...
    for cat_feature in categorical_features:
        for target in targets:
            # Calcular média do target por categoria
            target_mean = df_treino.groupby(cat_feature)[target].mean()
```

**FEATURES CRIADAS**:
- `categoria_target_enc_vendeu`
- `categoria_target_enc_quantidade` ❌
- `tipo_loja_target_enc_vendeu`
- `tipo_loja_target_enc_quantidade` ❌
- `zipcode_target_enc_vendeu`
- `zipcode_target_enc_quantidade` ❌

**IMPACTO**: Mesmo calculado apenas no treino, o target encoding usa a média de `quantidade` que é o target que queremos prever, criando vazamento.

### 2.3. Faturamento (Correlação 0.90)

**PROBLEMA**: `faturamento` tem correlação de 0.90 com `quantidade` porque é calculado como `quantidade * preço`.

```python
# No notebook 09:
dados_treino_renamed = dados_treino.rename(columns={
    'quantity': 'quantidade',
    'net_value': 'faturamento'  # ❌ faturamento = quantidade * preço
})
```

### 2.4. Combinação de Dados para Features Temporais

**PROBLEMA POTENCIAL**: No notebook 10, os dados são combinados temporariamente:

```python
# ETAPA 2: Combinar temporariamente para features temporais
dados_combinados = pd.concat([train_data, validation_data], ignore_index=True)

# Aplicar features que precisam da série temporal completa
dados_combinados = criar_features_de_lag(dados_combinados)
dados_combinados = criar_features_rolling_window(dados_combinados)
```

**RISCO**: Ao combinar antes de criar features, informações do futuro (validação) podem influenciar features do passado (treino) através das funções rolling e groupby.

## 3. Por que WMAPE = 0.0%?

O WMAPE está em 0% porque o modelo está conseguindo prever perfeitamente (ou quase) o target devido aos vazamentos:

1. **`quantidade_max_4w`** contém informação sobre o valor máximo recente, que pode ser o próprio valor atual
2. **Target encoding de quantidade** contém a média do target por categoria
3. **`faturamento`** é praticamente o target multiplicado por uma constante

Com essas features, o modelo consegue "adivinhar" o target com precisão quase perfeita.

## 4. Correções Necessárias

### 4.1. No Notebook 10 - Remover features com vazamento:

```python
def criar_features_rolling_window(df):
    # ... código existente ...

    df['quantidade_media_4w'] = rolling_window.mean()...
    df['quantidade_std_4w'] = rolling_window.std()...
    # REMOVER estas duas linhas:
    # df['quantidade_max_4w'] = rolling_window.max()...
    # df['quantidade_min_4w'] = rolling_window.min()...
```

### 4.2. No Notebook 10 - Remover ou modificar Target Encoding:

Opção 1 - Remover completamente:
```python
# Comentar ou remover as chamadas:
# mapas_te = criar_mapas_target_encoding(train_features)
# train_features = aplicar_mapas_target_encoding(train_features, mapas_te)
# validation_features = aplicar_mapas_target_encoding(validation_features, mapas_te)
```

Opção 2 - Usar apenas para `vendeu` (classificação):
```python
targets = ['vendeu']  # Remover 'quantidade' da lista
```

### 4.3. Não usar `faturamento`:

Já está sendo excluído no pipeline final, mas deve ser removido desde a origem.

### 4.4. Separar completamente treino e validação:

```python
# Criar features separadamente, sem combinar
train_features = criar_features_de_lag(train_data)
train_features = criar_features_rolling_window(train_features)
# ... etc

validation_features = criar_features_de_lag(validation_data)
validation_features = criar_features_rolling_window(validation_features)
# ... etc
```

## 5. Validação da Correção

Após aplicar as correções:

1. **WMAPE esperado**: Entre 50% e 150% (faixa realista para esse tipo de problema)
2. **MAE esperado**: Entre 2 e 5 unidades
3. **Feature importance**: Features de lag e médias devem dominar, não max/min
4. **Correlação predição vs real**: Entre 0.3 e 0.7 (não próximo de 1.0)

## 6. Recomendação Final

**AÇÃO IMEDIATA**:
1. Re-executar o Notebook 10 com as correções
2. Regenerar os arquivos `train_features.parquet` e `validation_features.parquet`
3. Re-executar o pipeline final

**OU**

**ALTERNATIVA RÁPIDA**:
No pipeline final (`notebook_vm_completo.ipynb`), adicionar na lista de exclusão:
```python
exclude_cols = [
    # ... existentes ...
    'quantidade_max_4w',
    'quantidade_min_4w',
    'categoria_target_enc_quantidade',
    'tipo_loja_target_enc_quantidade',
    'zipcode_target_enc_quantidade',
    'faturamento'
]
```

Isso removerá os vazamentos sem precisar regenerar os arquivos.

## Conclusão

O problema de WMAPE = 0.0% é causado por múltiplos vazamentos de dados introduzidos durante a engenharia de features no Notebook 10. As features `quantidade_max_4w`, `quantidade_min_4w` e o target encoding de `quantidade` estão permitindo que o modelo "veja" o target que deveria prever, resultando em predições perfeitas artificiais.

A correção requer:
1. Remover features que usam informação do target atual
2. Garantir que target encoding seja usado apenas para features de classificação
3. Separar completamente o processamento de treino e validação

Com essas correções, o WMAPE deve retornar para valores realistas entre 50-150%.