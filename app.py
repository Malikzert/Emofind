import os, csv, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS

ID_STOPWORDS = STOPWORDS | {
    'dan', 'atau', 'di', 'ke', 'dari', 'yang', 'ini', 'itu', 'dengan',
    'untuk', 'pada', 'adalah', 'akan', 'telah', 'sudah', 'bisa', 'dapat',
    'tidak', 'ada', 'juga', 'oleh', 'sebagai', 'dalam', 'dan', 'saya',
    'dia', 'kami', 'kita', 'mereka', 'anda', 'ia', 'si', 'se', 'agar',
    'supaya', 'karena', 'sebab', 'maka', 'maka dari itu', 'sehingga',
    'tetapi', 'namun', 'melainkan', 'sedangkan', 'sementara itu',
    'lalu', 'kemudian', 'setelah itu', 'selanjutnya', 'tentang',
    'mengenai', 'menurut', 'antara', 'seperti', 'bagaikan', 'bagai',
    'ibarat', 'yakni', 'yaitu', 'bahwa', 'ialah', 'adalah', 'ya',
    'apakah', 'siapa', 'mengapa', 'bagaimana', 'bila', 'bilamana',
    'manakala', 'semenjak', 'sejak', 'selama', 'tatkala', 'ketika',
    'kerap', 'sering', 'seringkali', 'kadang', 'kadangkala', 'acapkali',
    'pernah', 'pernahkah', 'jarang', 'hampir', 'hampir-hampir',
    'saja', 'lagi', 'malah', 'malahan', 'bahkan', 'apalagi',
    'jika', 'kalau', 'apabila', 'asalkan', 'asalkan saja',
    'walaupun', 'meskipun', 'biarpun', 'sekalipun', 'kendatipun',
    'niscaya', 'pasti', 'tentu', 'tentulah', 'harus', 'mau', 'ingin',
    'hendak', 'mari', 'ayo', 'silakan', 'tolong', 'coba',
    'maaf', 'terima kasih', 'selamat', 'semoga', 'mudah-mudahan',
    'hai', 'wahai', 'aduh', 'aduhai', 'oh', 'wah',
    'ah', 'hai', 'eh', 'hai', 'wahai', 'hai', 'hai',
    'loh', 'dong', 'kok', 'sih', 'deh', 'pun', 'kan',
    'i', 'you', 'we', 'they', 'he', 'she', 'it', 'me', 'us', 'them',
    'my', 'your', 'his', 'her', 'its', 'our', 'their', 'mine', 'yours',
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'as', 'is', 'am', 'are', 'was', 'were',
    'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
    'will', 'would', 'shall', 'should', 'may', 'might', 'must', 'can',
    'could', 'this', 'that', 'these', 'those', 'it', 'its', 'not',
    'no', 'nor', 'so', 'if', 'then', 'than', 'too', 'very', 'just',
    'about', 'all', 'each', 'every', 'own', 'same', 'other', 'another',
    'some', 'any', 'both', 'few', 'more', 'most', 'many', 'much',
    'film', 'movie', 'file', 'serial', 'series', 'episode', 'season',
}
from flask import Flask, render_template, request, jsonify, send_from_directory, send_file

from core.preprocessing import preprocess
from core.predictor import EmotionPredictor

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(app.root_path, 'static', 'uploads')
app.config['IMG_FOLDER'] = os.path.join(app.root_path, 'static', 'img')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['IMG_FOLDER'], exist_ok=True)

EMOSI_KE_SENTIMEN = {
    'SENANG': 'POSITIF', 'CINTA': 'POSITIF',
    'SEDIH': 'NEGATIF', 'TAKUT': 'NEGATIF',
    'MARAH': 'NEGATIF', 'JIJIK': 'NEGATIF',
}
SENTIMEN_WARNA = {
    'POSITIF': '#00e676', 'NEGATIF': '#ff5252', 'NETRAL': '#95a5a6'
}
WARNA_EMOSI = {
    'SENANG': '#00e676', 'CINTA': '#e84393', 'SEDIH': '#3498db',
    'MARAH': '#e74c3c', 'TAKUT': '#6c5ce7', 'JIJIK': '#f39c12',
    'NETRAL': '#95a5a6'
}

PREDICTOR = None
CSV_LABELED = os.path.join(app.root_path, 'dataset', 'GMaps_Review_Lexicon_Labeled.csv')
CSV_BALANCED = os.path.join(app.root_path, 'dataset', 'GMaps_Review_Balanced.csv')

def get_predictor():
    global PREDICTOR
    if PREDICTOR is not None:
        return PREDICTOR
    try:
        import tensorflow
    except ImportError:
        return None
    try:
        PREDICTOR = EmotionPredictor()
        return PREDICTOR
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return None

# ---- CHARTS & WORDCLOUDS ----

def _buat_chart(df, label_col='labels'):
    counts = df[label_col].value_counts()
    warna = [WARNA_EMOSI.get(k, '#95a5a6') for k in counts.index]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor('none')
    ax.set_facecolor('none')
    bars = ax.bar(counts.index, counts.values, color=warna, edgecolor='white', linewidth=1.2)
    ax.set_title('Distribusi Emosi', fontsize=14, fontweight='bold', pad=10, color='#e0e0e0')
    ax.set_ylabel('Jumlah', fontsize=11, color='#aaa')
    ax.tick_params(axis='x', labelsize=10, colors='#aaa', rotation=20)
    ax.tick_params(axis='y', labelsize=10, colors='#aaa')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#333')
    ax.spines['bottom'].set_color('#333')
    ax.yaxis.grid(True, linestyle='--', alpha=0.15)
    ax.set_axisbelow(True)
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(counts.values)*0.005,
                str(int(bar.get_height())), ha='center', fontsize=9, fontweight='bold', color='#ccc')
    fig.tight_layout()
    p = os.path.join(app.config['IMG_FOLDER'], 'bar_chart.png')
    fig.savefig(p, dpi=150, bbox_inches='tight', transparent=True)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(6, 5))
    fig2.patch.set_facecolor('none')
    wedges, texts, autotexts = ax2.pie(
        counts.values, labels=counts.index, autopct='%1.1f%%',
        colors=warna, startangle=90,
        textprops={'fontweight': 'bold', 'fontsize': 10, 'color': '#e0e0e0'},
        wedgeprops={'edgecolor': 'none', 'linewidth': 0}
    )
    for t in autotexts:
        t.set_fontsize(9)
        t.set_color('#fff')
    ax2.set_title('Proporsi Emosi', fontsize=14, fontweight='bold', pad=12, color='#e0e0e0')
    fig2.tight_layout()
    p2 = os.path.join(app.config['IMG_FOLDER'], 'pie_chart.png')
    fig2.savefig(p2, dpi=150, bbox_inches='tight', transparent=True)
    plt.close(fig2)
    return 'bar_chart.png', 'pie_chart.png'

def _buat_wordclouds(df, label_col='labels', text_col='Review'):
    out = {}
    for label in df[label_col].unique():
        texts = ' '.join(df[df[label_col]==label][text_col].dropna().astype(str))
        if not texts.strip():
            continue
        cmap = {'SENANG':'Greens','CINTA':'Reds','SEDIH':'Blues',
                'MARAH':'Oranges','TAKUT':'Purples','JIJIK':'Oranges','NETRAL':'Greys'}.get(label,'viridis')
        wc = WordCloud(width=700, height=350, background_color=None, mode='RGBA',
                       colormap=cmap, max_words=70, collocations=False,
                       stopwords=ID_STOPWORDS).generate(texts)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        fig.patch.set_facecolor('none')
        ax.set_facecolor('none')
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        fn = f'wordcloud_{label.lower()}.png'
        fig.savefig(os.path.join(app.config['UPLOAD_FOLDER'], fn),
                    dpi=150, bbox_inches='tight', transparent=True)
        plt.close(fig)
        out[label] = fn
    return out

# ---- ROUTES ----

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/dashboard')
def api_dashboard():
    source = request.args.get('source', 'balanced')
    path = CSV_BALANCED if source == 'balanced' else CSV_LABELED
    if not os.path.isfile(path):
        return jsonify({'error': 'Dataset tidak ditemukan'}), 404
    df = pd.read_csv(path, on_bad_lines='skip')
    chart_bar, chart_pie = _buat_chart(df)
    wcs = _buat_wordclouds(df)
    counts = df['labels'].value_counts()
    stats = {'total': len(df), 'labels': {k: int(v) for k, v in counts.items()}}
    return jsonify({
        'chart_bar': f'/static/img/{chart_bar}',
        'chart_pie': f'/static/img/{chart_pie}',
        'wordclouds': {k: f'/static/uploads/{v}' for k, v in wcs.items()},
        'stats': stats
    })

@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json() or {}
    review = data.get('review', '')
    if not review.strip():
        return jsonify({'error': 'Review kosong'}), 400
    predictor = get_predictor()
    if predictor is None:
        return jsonify({'error': 'Model belum tersedia. Jalankan model_comparison.ipynb dulu.'}), 503
    try:
        result = predictor.predict(review)
        result['sentimen'] = EMOSI_KE_SENTIMEN.get(result['label'], 'NETRAL')
        result['warna'] = WARNA_EMOSI.get(result['label'], '#95a5a6')
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict_csv', methods=['POST'])
def api_predict_csv():
    file = request.files.get('file')
    if not file:
        return jsonify({'error': 'File tidak ditemukan'}), 400
    predictor = get_predictor()
    if predictor is None:
        return jsonify({'error': 'Model belum tersedia'}), 503

    df = pd.read_csv(file, on_bad_lines='skip')
    col = 'Review' if 'Review' in df.columns else df.columns[0]
    df['Review_Clean'] = df[col].apply(preprocess)
    preds = df['Review_Clean'].apply(lambda x: predictor.predict(x))
    df['label_emosi'] = preds.apply(lambda x: x['label'])
    df['label_prediksi'] = df['label_emosi'].apply(lambda x: EMOSI_KE_SENTIMEN.get(x, 'NETRAL'))
    df['confidence'] = preds.apply(lambda x: x['confidence'])

    out = os.path.join(app.config['UPLOAD_FOLDER'], 'hasil_prediksi.csv')
    df.to_csv(out, index=False, quoting=csv.QUOTE_ALL)

    stats = df['label_prediksi'].value_counts().to_dict()
    for k in ('POSITIF','NEGATIF','NETRAL'):
        stats.setdefault(k, 0)
    return jsonify({'redirect': '/result_csv'})

@app.route('/api/preview')
def api_preview():
    path = CSV_BALANCED
    if not os.path.isfile(path):
        return jsonify({'error': 'Dataset tidak ditemukan'}), 404
    df = pd.read_csv(path, on_bad_lines='skip')
    page = request.args.get('page', 1, type=int)
    limit = 20
    total = len(df)
    pages = max(1, (total + limit - 1) // limit)
    page = max(1, min(page, pages))
    start = (page - 1) * limit
    subset = df.iloc[start:start + limit]
    rows = []
    for _, r in subset.iterrows():
        rows.append({'review': str(r.get('Review', ''))[:120],
                     'label': r.get('labels', ''),
                     'tempat': r.get('Nama Tempat', '')})
    return jsonify({'rows': rows, 'total': total, 'page': page, 'pages': pages})

@app.route('/api/comparison')
def api_comparison():
    data = [
        {'model': 'Word2Vec + LSTM', 'accuracy': 0.9951, 'f1': 0.9950, 'best': True},
        {'model': 'TF-IDF + SVM', 'accuracy': 0.9885, 'f1': 0.9884},
        {'model': 'TF-IDF + Logistic Regression', 'accuracy': 0.9849, 'f1': 0.9848},
        {'model': 'TF-IDF + Naive Bayes', 'accuracy': 0.9355, 'f1': 0.9344},
        {'model': 'TF-IDF + Random Forest', 'accuracy': 0.9098, 'f1': 0.9140},
    ]
    return jsonify(data)

@app.route('/api/download_model')
def api_download_model():
    p = os.path.join(app.root_path, 'saved_models', 'lstm_w2v_model.h5')
    if not os.path.isfile(p):
        return jsonify({'error': 'Model belum ada'}), 404
    return send_file(p, as_attachment=True, download_name='lstm_w2v_model.h5')

@app.route('/api/download_word2vec')
def api_download_word2vec():
    p = os.path.join(app.root_path, 'saved_models', 'word2vec.model')
    if not os.path.isfile(p):
        return jsonify({'error': 'Word2Vec model belum ada'}), 404
    return send_file(p, as_attachment=True, download_name='word2vec.model')

@app.route('/api/download_artifacts')
def api_download_artifacts():
    p = os.path.join(app.root_path, 'saved_models', 'artifacts.pkl')
    if not os.path.isfile(p):
        return jsonify({'error': 'Artifacts belum ada'}), 404
    return send_file(p, as_attachment=True, download_name='artifacts.pkl')

@app.route('/result_csv')
def result_csv():
    return render_template('result_csv.html')

@app.route('/api/result_csv')
def api_result_csv():
    out = os.path.join(app.config['UPLOAD_FOLDER'], 'hasil_prediksi.csv')
    if not os.path.isfile(out):
        return jsonify({'error': 'Belum ada hasil prediksi'}), 404
    df = pd.read_csv(out, on_bad_lines='skip')
    page = request.args.get('page', 1, type=int)
    limit = 30
    total = len(df)
    pages = max(1, (total + limit - 1) // limit)
    page = max(1, min(page, pages))
    start = (page - 1) * limit
    subset = df.iloc[start:start + limit]
    rows = []
    for _, r in subset.iterrows():
        rows.append({
            'no': int(r.name + 1),
            'review': str(r.get('Review', ''))[:150],
            'emosi': r.get('label_emosi', ''),
            'sentimen': r.get('label_prediksi', ''),
            'confidence': float(r.get('confidence', 0)),
        })
    stats = df['label_prediksi'].value_counts().to_dict()
    for k in ('POSITIF','NEGATIF','NETRAL'):
        stats.setdefault(k, 0)
    return jsonify({'rows': rows, 'stats': stats, 'total': total,
                    'page': page, 'pages': pages})

@app.route('/api/download_csv')
def api_download_csv():
    out = os.path.join(app.config['UPLOAD_FOLDER'], 'hasil_prediksi.csv')
    if not os.path.isfile(out):
        return jsonify({'error': 'File tidak ditemukan'}), 404
    return send_file(out, as_attachment=True, download_name='hasil_prediksi.csv')

if __name__ == '__main__':
    app.run(debug=True)
