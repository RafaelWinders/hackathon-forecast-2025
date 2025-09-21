# 📚 Organização dos Notebooks - Submissão 3

## ✅ Notebooks Principais (Executar nesta ordem)

### Pipeline de Forecast - Dois Estágios

1. **09-Divisao-Dados-Validacao-Temporal.ipynb**
   - Divisão temporal dos dados (52 semanas treino, 4 validação)
   - Criação de features temporais básicas
   - Salva: `train_features.parquet` e `validation_features.parquet`

2. **10-Engenharia-Features-Avancada.ipynb**
   - Feature engineering avançado (56 features)
   - Lags, médias móveis, EWMA, volatilidade
   - Target encoding para categóricas
   - Atualiza os arquivos parquet com novas features

3. **11-Treinamento-Modelo-Classificacao.ipynb**
   - Modelo de classificação binária (vendeu/não vendeu)
   - **Versão 3.0 MELHORADA** com correções:
     - Threshold otimizado: 0.75 (era 0.9)
     - Target encoding implementado
     - Regularização balanceada
     - Trials=1 para teste rápido
   - Salva: ensemble de classificadores

4. **12-Treinamento-Modelo-Regressao-Vendas.ipynb**
   - Modelo de regressão para quantidade
   - **Versão V2 WMAPE-FOCUSED** com:
     - Sem transformação log1p
     - Features focadas em WMAPE
     - Post-processamento com calibração
     - Trials=1 para teste rápido
   - Salva: ensemble de regressores

5. **13-Pipeline-Final-Dois-Estagios.ipynb**
   - Pipeline integrado completo
   - **Versão MELHORADA** com:
     - Integração dos modelos otimizados
     - Avaliação completa com WMAPE
     - Geração de submissão com filtragem de zeros
     - Tratamento de incompatibilidade de features

## 📖 Notebooks de Documentação e Estudos

Estes notebooks foram usados para experimentação e desenvolvimento:

- **09-[doc e estudos]Divisao-Dados-Validacao-Temporal.ipynb** - Versão original com estudos
- **11-[doc e estudos]Treinamento-Modelo-Classificacao.ipynb** - Primeira versão do classificador
- **11-[doc e estudos]Treinamento-Modelo-Classificacao-v1.ipynb** - Versão intermediária
- **11b-[doc e estudos]Otimizacao-Threshold-WMAPE.ipynb** - Experimentos de otimização de threshold
- **11b-[doc e estudos]Otimizacao-Threshold-WMAPE-v1.ipynb** - Versão alternativa
- **12-[doc e estudos]Treinamento-Modelo-Regressao-Vendas.ipynb** - Primeira versão do regressor
- **12-[doc e estudos]Treinamento-Modelo-Regressao-Vendas-v1.ipynb** - Versão intermediária
- **13-[doc e estudos]Pipeline-Final-Dois-Estagios.ipynb** - Pipeline original
- **13-[doc e estudos]Pipeline-Final-Dois-Estagios-v1.ipynb** - Versão intermediária

## 🚀 Configurações Principais

### Para Teste Rápido (Atual)
- **Trials Optuna**: 1
- **Threshold Classificador**: 0.75
- **Transformação Target**: Nenhuma (sem log1p)
- **Calibração Global**: Disponível para ajuste

### Para Produção (Recomendado)
- **Trials Optuna**: 20-50
- **Threshold Classificador**: 0.70-0.75
- **Calibração Global**: 2.5-3.5x
- **Predição Mínima**: 1.0-2.0

## 📊 Resultados Atuais

- **WMAPE**: 91.3% (meta < 40%)
- **AUC Classificador**: 0.872
- **F1-Score**: 0.788
- **Subestimação**: Prevê 21% do volume real

## 💡 Como Melhorar

1. **Aumentar trials** nos notebooks 11 e 12 (de 1 para 20-50)
2. **Ajustar calibração** no notebook 13 (aumentar para 3.0x)
3. **Reduzir threshold** se necessário (testar 0.70 ou 0.65)
4. **Aumentar predição mínima** para 2.0

## 📝 Notas

- Os notebooks principais estão otimizados para execução rápida (trials=1)
- Cada notebook é independente e pode ser executado isoladamente
- Os resultados são salvos em `data/submissao3/`
- A submissão final é gerada pelo notebook 13 com filtragem automática de zeros