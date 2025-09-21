import os

print("🔍 Verificando arquivos...")
print(f"Diretório atual: {os.getcwd()}")
print("-" * 50)

# Verificar diferentes possíveis locais
paths_to_check = [
    "data/submissao3/",
    "../data/submissao3/",
    "notebooks/../data/submissao3/",
    "../../data/submissao3/"
]

for path in paths_to_check:
    if os.path.exists(path):
        print(f"\n✅ Pasta encontrada: {path}")
        files = os.listdir(path)
        parquet_files = [f for f in files if f.endswith('.parquet')]
        pkl_files = [f for f in files if f.endswith('.pkl')]

        print(f"   Arquivos .parquet: {parquet_files[:5]}")  # Mostrar apenas primeiros 5
        print(f"   Arquivos .pkl: {pkl_files[:5]}")

        # Verificar arquivos específicos
        if 'train_features.parquet' in files:
            print(f"   ✅ train_features.parquet ENCONTRADO!")
        if 'validation_features.parquet' in files:
            print(f"   ✅ validation_features.parquet ENCONTRADO!")
    else:
        print(f"❌ Pasta não existe: {path}")

print("\n" + "=" * 50)
print("SOLUÇÃO:")
print("=" * 50)

# Determinar o caminho correto
correct_path = None
for path in paths_to_check:
    if os.path.exists(path) and os.path.exists(os.path.join(path, 'train_features.parquet')):
        correct_path = path
        break

if correct_path:
    print(f"✅ Use este caminho no notebook:")
    print(f"   train_df = pd.read_parquet('{correct_path}train_features.parquet')")
    print(f"   val_df = pd.read_parquet('{correct_path}validation_features.parquet')")
else:
    print("❌ Arquivos não encontrados!")
    print("Execute o notebook 10 primeiro para gerar os arquivos.")