import json

with open('lexicon_labeling.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# New cells to insert after cell 19 (the last code cell before "SELESAI")
# Current cells: 0=markdown, 1=code(imports), 2=markdown, 3=code(load), 4=code(info), 
#   5=markdown, 6=code(clean), 7=markdown, 8=code(lexicon), 9=markdown, 10=markdown, 
#   11=code(label), 12=code(sample), 13=markdown, 14=code(eval), 15=code(cm), 
#   16=markdown, 17=code(netral), 18=markdown, 19=code(viz), 20=markdown, 21=code(export), 22=code(selesai)

# Find the export cell (currently index 21) and the "SELESAI" cell (index 22)
# We need to insert SMOTE cells before the export

new_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 9. SMOTE — Mengatasi Imbalance\n",
            "\n",
            "Gunakan **SMOTE** (Synthetic Minority Over-sampling Technique) untuk menyeimbangkan distribusi kelas.\n",
            "Data teks di-vectorize dulu dengan TF-IDF, lalu SMOTE membuat sampel sintetis untuk kelas minoritas."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "try:\n",
            "    from imblearn.over_sampling import SMOTE\n",
            "except ImportError:\n",
            "    !pip install imbalanced-learn -q\n",
            "    from imblearn.over_sampling import SMOTE\n",
            "\n",
            "from sklearn.feature_extraction.text import TfidfVectorizer\n",
            "from collections import Counter\n",
            "\n",
            "print('Library siap!')"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Ambil data yang sudah dilabel (non-NETRAL)\n",
            "df_smote = df[df['label_emosi'] != 'NETRAL'].copy()\n",
            "print(f'Data sebelum SMOTE: {len(df_smote)}')\n",
            "print(Counter(df_smote['label_emosi']))"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Vectorize teks dengan TF-IDF\n",
            "vec = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))\n",
            "X_vec = vec.fit_transform(df_smote['Review_Clean'])\n",
            "y = df_smote['label_emosi'].values\n",
            "\n",
            "print(f'TF-IDF shape: {X_vec.shape}')\n",
            "print(f'Labels shape: {len(y)}')"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Terapkan SMOTE\n",
            "smote = SMOTE(random_state=42, k_neighbors=3)\n",
            "X_res, y_res = smote.fit_resample(X_vec, y)\n",
            "\n",
            "print(f'Data sesudah SMOTE: {len(X_res.toarray())}')\n",
            "print(Counter(y_res))"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Visualisasi perbandingan distribusi\n",
            "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))\n",
            "\n",
            "before = Counter(y)\n",
            "after = Counter(y_res)\n",
            "labels = sorted(before.keys())\n",
            "\n",
            "colors = ['#00e676','#e84393','#3498db','#e74c3c','#6c5ce7','#f39c12']\n",
            "\n",
            "ax1.bar(labels, [before[l] for l in labels], color=colors, edgecolor='white')\n",
            "ax1.set_title('Sebelum SMOTE', fontsize=14, fontweight='bold')\n",
            "ax1.tick_params(axis='x', rotation=30)\n",
            "ax1.yaxis.grid(True, linestyle='--', alpha=0.3)\n",
            "for i, l in enumerate(labels):\n",
            "    ax1.text(i, before[l] + 20, str(before[l]), ha='center', fontsize=9, fontweight='bold')\n",
            "\n",
            "ax2.bar(labels, [after[l] for l in labels], color=colors, edgecolor='white')\n",
            "ax2.set_title('Sesudah SMOTE', fontsize=14, fontweight='bold')\n",
            "ax2.tick_params(axis='x', rotation=30)\n",
            "ax2.yaxis.grid(True, linestyle='--', alpha=0.3)\n",
            "for i, l in enumerate(labels):\n",
            "    ax2.text(i, after[l] + 20, str(after[l]), ha='center', fontsize=9, fontweight='bold')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 10. Ekspor Hasil\n",
            "\n",
            "Ekspor dua versi dataset: original dan SMOTE-balanced."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Ekspor dataset original (dengan NETRAL)\n",
            "output_original = 'dataset/GMaps_Review_Lexicon_Labeled.csv'\n",
            "df_export = df[['Review_Clean', 'label_emosi', 'Nama Tempat', 'Wisatawan Lokal']].copy()\n",
            "df_export.columns = ['Review', 'labels', 'Nama Tempat', 'Wisatawan Lokal']\n",
            "df_export.to_csv(output_original, index=False, quoting=1)\n",
            "print(f'Original   : {output_original} ({len(df_export)} rows)')"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 2. Ekspor dataset balanced (SMOTE) — tanpa NETRAL\n",
            "# Reconstruct feature names untuk mapping\n",
            "feature_names = vec.get_feature_names_out()\n",
            "\n",
            "df_balanced = pd.DataFrame(X_res.toarray(), columns=feature_names)\n",
            "df_balanced['labels'] = y_res\n",
            "\n",
            "output_balanced = 'dataset/GMaps_Review_Balanced_SMOTE.csv'\n",
            "df_balanced.to_csv(output_balanced, index=False)\n",
            "print(f'Balanced    : {output_balanced} ({len(df_balanced)} rows)')\n",
            "print(f'\\nDistribusi setelah SMOTE:')\n",
            "print(df_balanced['labels'].value_counts().to_string())"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('SELESAI')\n",
            "print('Rekomendasi:')\n",
            "print('1. GMaps_Review_Lexicon_Labeled.csv -> data original dengan NETRAL')\n",
            "print('2. GMaps_Review_Balanced_SMOTE.csv   -> data balanced (SMOTE) tanpa NETRAL')\n",
            "print('3. Dataset balanced siap untuk training model ML')"
        ]
    }
]

# Replace old export cells (21=markdown, 22=code(export), 23=code(selesai)) with new SMOTE cells
# Find them by content
old_export_md = None
old_export_code = None
old_selesai_code = None
for i, cell in enumerate(nb['cells']):
    src = ''.join(cell['source']) if isinstance(cell['source'], list) else str(cell['source'])
    if '## 8. Ekspor Hasil' in src:
        old_export_md = i
    elif "output_path = 'dataset/GMaps_Review_Lexicon_Labeled.csv'" in src:
        old_export_code = i
    elif "print('SELESAI')" in src:
        old_selesai_code = i

# Remove old export/export markdown/selesai cells (in reverse order)
if old_selesai_code is not None:
    del nb['cells'][old_selesai_code]
if old_export_code is not None:
    del nb['cells'][old_export_code]
if old_export_md is not None:
    del nb['cells'][old_export_md]

# Append new cells
nb['cells'].extend(new_cells)

with open('lexicon_labeling.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

n_cells = len(nb['cells'])
print(f'Updated! Total cells: {n_cells}')
print(f'Viz cell index: {old_export_md}')
print(f'Export cell index: {old_export_code}')
print(f'Selesai cell index: {old_selesai_code}')
