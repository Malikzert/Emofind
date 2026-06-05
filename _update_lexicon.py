import json

def update_notebook(path):
    with open(path, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    EMOSI_POSITIF = {'SENANG', 'CINTA'}
    EMOSI_NEGATIF = {'SEDIH', 'MARAH', 'TAKUT', 'JIJIK'}

    FUNC_CODE = [
        "\n",
        "EMOSI_POSITIF = {'SENANG', 'CINTA'}\n",
        "EMOSI_NEGATIF = {'SEDIH', 'MARAH', 'TAKUT', 'JIJIK'}\n",
        "\n",
        "def determine_sentimen(scores):\n",
        "    pos = sum(scores.get(e, 0) for e in EMOSI_POSITIF)\n",
        "    neg = sum(scores.get(e, 0) for e in EMOSI_NEGATIF)\n",
        "    if pos > neg:\n",
        "        return 'POSITIF'\n",
        "    if neg > pos:\n",
        "        return 'NEGATIF'\n",
        "    return 'NETRAL'\n",
        "\n",
        "\n",
    ]

    for cell in nb['cells']:
        src_joined = ''.join(cell['source'])

        # Add determine_sentimen function and sentimen column to lexicon labeling cell
        if 'def label_with_lexicon' in src_joined and "df['skor_emosi']" in src_joined:
            new_src = []
            for line in cell['source']:
                new_src.append(line)
                if "df['skor_emosi']" in line:
                    new_src.append("df['sentimen'] = df['skor_emosi'].apply(determine_sentimen)\n")

            insert_idx = None
            for j, line in enumerate(new_src):
                if "results = df['Review_Clean']" in line:
                    insert_idx = j
                    break

            if insert_idx is not None:
                for line in reversed(FUNC_CODE):
                    new_src.insert(insert_idx, line)

            cell['source'] = new_src
            print(f'  + Added determine_sentimen function and sentimen column')

        # Update export cell 1 (original with NETRAL)
        if "'Review_Clean', 'label_emosi'" in src_joined and "Nama_Tempat" in src_joined:
            for j, line in enumerate(cell['source']):
                if "'Review_Clean', 'label_emosi'" in line:
                    cell['source'][j] = line.replace(
                        "'Review_Clean', 'label_emosi', 'Nama Tempat', 'Wisatawan Lokal'",
                        "'Review_Clean', 'label_emosi', 'sentimen', 'Nama Tempat', 'Wisatawan Lokal'"
                    )
                if "['Review', 'labels'" in line:
                    cell['source'][j] = line.replace(
                        "['Review', 'labels', 'Nama_Tempat', 'Wisatawan_Lokal']",
                        "['Review', 'labels', 'sentimen', 'Nama_Tempat', 'Wisatawan_Lokal']"
                    )
            print(f'  + Added sentimen to original export')

        # Update export cell 2 (balanced)
        if "df_balanced = X_res.rename" in src_joined:
            for j, line in enumerate(cell['source']):
                if "X_res['labels'] = y_res" in line:
                    cell['source'].insert(j + 1, "X_res['sentimen'] = X_res['labels'].map(lambda l: 'POSITIF' if l in EMOSI_POSITIF else 'NEGATIF')\n")
                    break
            print(f'  + Added sentimen to balanced export')

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    print(f'Finished: {path}')

# Update both notebooks
for nb_name in ['lexicon_labeling_executed.ipynb', 'lexicon_labeling.ipynb']:
    nb_path = rf'D:\SEMESTER 6\TEXT MINING\Project\{nb_name}'
    try:
        print(f'\nProcessing {nb_name}...')
        update_notebook(nb_path)
    except Exception as e:
        print(f'Error with {nb_name}: {e}')
