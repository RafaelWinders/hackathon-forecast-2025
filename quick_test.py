"""
Script rápido para testar o pipeline otimizado
Execute: python quick_test.py
"""

import pandas as pd
import numpy as np
import os
import sys

print("=" * 70)
print("TESTE RÁPIDO DO PIPELINE OTIMIZADO")
print("=" * 70)

# 1. Verificar se os dados existem
print("\n1. Verificando dados...")
data_paths = [
    'data/submissao3/train_features.parquet',
    '../data/submissao3/train_features.parquet'
]

data_path = None
for path in data_paths:
    if os.path.exists(path):
        data_path = path.replace('train_features.parquet', '')
        print(f"   ✅ Dados encontrados em: {data_path}")
        break

if not data_path:
    print("   ❌ ERRO: Dados não encontrados!")
    print("   Execute o notebook 10 primeiro!")
    sys.exit(1)

# 2. Carregar uma amostra dos dados
print("\n2. Carregando amostra dos dados...")
train_df = pd.read_parquet(f'{data_path}train_features.parquet')
val_df = pd.read_parquet(f'{data_path}validation_features.parquet')

# Usar apenas uma amostra pequena para teste rápido
train_sample = train_df.sample(min(10000, len(train_df)), random_state=42)
val_sample = val_df.sample(min(5000, len(val_df)), random_state=42)

print(f"   Treino: {train_sample.shape}")
print(f"   Validação: {val_sample.shape}")

# 3. Estatísticas básicas
print("\n3. Estatísticas do target:")
print(f"   Média quantidade (treino): {train_sample['quantidade'].mean():.2f}")
print(f"   % vendeu=1 (treino): {train_sample['vendeu'].mean()*100:.1f}%")
print(f"   Média quantidade (val): {val_sample['quantidade'].mean():.2f}")
print(f"   % vendeu=1 (val): {val_sample['vendeu'].mean()*100:.1f}%")

print("\n✅ Teste concluído! Os dados estão prontos.")
print(f"📂 Use este caminho no notebook: {data_path}")
print("\n🚀 Próximos passos:")
print("   1. Execute Kernel → Restart & Run All no notebook")
print("   2. Ou execute as células na ordem: 1, 2, 3, 4...")