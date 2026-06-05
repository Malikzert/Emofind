"""
Per-review detailed analysis module.
Combines lexicon analysis + model prediction analysis to generate
comprehensive explanations for each prediction result.
"""

import numpy as np

EMOSI_POSITIF = {'SENANG', 'CINTA'}
EMOSI_NEGATIF = {'SEDIH', 'TAKUT', 'MARAH', 'JIJIK'}

URUTAN_EMOSI = ['SENANG', 'CINTA', 'SEDIH', 'MARAH', 'TAKUT', 'JIJIK']

WARNA_EMOSI = {
    'SENANG': '#00e676', 'CINTA': '#e84393', 'SEDIH': '#3498db',
    'MARAH': '#e74c3c', 'TAKUT': '#6c5ce7', 'JIJIK': '#f39c12',
    'NETRAL': '#95a5a6'
}


def analisis_lexicon(text, lexicon):
    text_lower = text.lower()
    matched_words = {}
    emotion_scores = {}

    for emosi in URUTAN_EMOSI:
        if emosi not in lexicon:
            emotion_scores[emosi] = 0
            continue
        matched = []
        total = 0
        for kw, s in lexicon[emosi].items():
            if kw in text_lower:
                matched.append({'kata': kw, 'skor': s})
                total += s
        if matched:
            matched_words[emosi] = matched
        emotion_scores[emosi] = total

    pos_score = sum(emotion_scores.get(e, 0) for e in EMOSI_POSITIF)
    neg_score = sum(emotion_scores.get(e, 0) for e in EMOSI_NEGATIF)

    if pos_score > neg_score:
        sentimen = 'POSITIF'
    elif neg_score > pos_score:
        sentimen = 'NEGATIF'
    else:
        sentimen = 'NETRAL'

    emosi_terkuat = max(emotion_scores, key=emotion_scores.get)
    skor_terkuat = emotion_scores[emosi_terkuat]

    return {
        'matched_words': matched_words,
        'emotion_scores': emotion_scores,
        'emosi_terkuat': emosi_terkuat if skor_terkuat > 0 else None,
        'skor_terkuat': skor_terkuat,
        'sentimen': {
            'positif_score': pos_score,
            'negatif_score': neg_score,
            'hasil': sentimen
        }
    }


def analisis_model(predictor_result, tokens, word_index, vocab_size):
    label = predictor_result['label']
    confidence = predictor_result['confidence']
    probs = predictor_result['probabilities']

    sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    top_label, top_prob = sorted_probs[0]
    runner_up_label, runner_up_prob = sorted_probs[1] if len(sorted_probs) > 1 else (None, 0)
    margin = top_prob - runner_up_prob

    known_tokens = [w for w in tokens if w in word_index]
    unknown_tokens = [w for w in tokens if w not in word_index]
    coverage = len(known_tokens) / max(len(tokens), 1) * 100

    if confidence >= 0.95:
        confidence_level = 'Sangat Tinggi'
    elif confidence >= 0.80:
        confidence_level = 'Tinggi'
    elif confidence >= 0.60:
        confidence_level = 'Sedang'
    else:
        confidence_level = 'Rendah'

    total_vocab = len(word_index)

    return {
        'top_emoji': label,
        'confidence': confidence,
        'confidence_level': confidence_level,
        'confidence_label': confidence_level,
        'margin': margin,
        'runner_up': {
            'label': runner_up_label,
            'prob': runner_up_prob
        },
        'tokens': {
            'total': len(tokens),
            'dikenali': known_tokens[:30],
            'tidak_dikenali': unknown_tokens[:20],
            'jumlah_dikenali': len(known_tokens),
            'jumlah_tidak_dikenali': len(unknown_tokens),
            'coverage_persen': round(coverage, 1)
        },
        'probabilities': sorted_probs,
        'vocab_info': {
            'total_kosakata': total_vocab,
            'batas_kosakata': vocab_size
        }
    }


def buat_penjelasan(text, lexicon_analysis, model_analysis, lexicon_sentimen, model_label):
    label_pred = model_analysis['top_emoji']
    conf = model_analysis['confidence']
    margin = model_analysis['margin']
    runner_up = model_analysis['runner_up']
    lex_emosi_terkuat = lexicon_analysis['emosi_terkuat']
    lex_matched = lexicon_analysis['matched_words']
    tokens_info = model_analysis['tokens']

    bagian = []

    if not text.strip():
        bagian.append("Teks kosong, tidak dapat dianalisis.")
        return "\n".join(bagian)

    if tokens_info['jumlah_dikenali'] == 0:
        bagian.append("Model tidak mengenali kata apapun dalam teks ini. Semua kata di luar kosakata model.")
    elif tokens_info['coverage_persen'] < 50:
        bagian.append(f"Model hanya mengenali {tokens_info['coverage_persen']}% kata dalam teks. "
                      f"Banyak kata tidak dikenal sehingga prediksi kurang optimal.")
    else:
        bagian.append(f"Model mengenali {tokens_info['coverage_persen']}% kata dari total {tokens_info['total']} kata.")

    penjelasan_emosi = f"Model memprediksi emosi **{label_pred}**"
    if conf >= 0.90:
        penjelasan_emosi += f" dengan keyakinan sangat tinggi ({conf*100:.1f}%)"
    elif conf >= 0.70:
        penjelasan_emosi += f" dengan keyakinan tinggi ({conf*100:.1f}%)"
    elif conf >= 0.50:
        penjelasan_emosi += f" dengan keyakinan sedang ({conf*100:.1f}%)"
    else:
        penjelasan_emosi += f" dengan keyakinan rendah ({conf*100:.1f}%)"

    if margin > 0.3:
        penjelasan_emosi += f", unggul jauh dari emosi {runner_up['label']} (selisih {margin*100:.1f}%)."
    elif margin > 0.1:
        penjelasan_emosi += f", cukup unggul dari emosi {runner_up['label']} (selisih {margin*100:.1f}%)."
    else:
        penjelasan_emosi += f", tipis dari emosi {runner_up['label']} (selisih {margin*100:.1f}%)."

    bagian.append(penjelasan_emosi)

    if lex_emosi_terkuat:
        if lex_emosi_terkuat == label_pred:
            bagian.append(f"Analisis leksikon mendukung: kata-kata dalam teks paling banyak "
                          f"mencocokkan emosi **{lex_emosi_terkuat}** dengan skor {lexicon_analysis['skor_terkuat']}.")
        else:
            bagian.append(f"Menarik: leksikon menunjukkan kecenderungan ke **{lex_emosi_terkuat}** "
                          f"(skor {lexicon_analysis['skor_terkuat']}), namun model memilih **{label_pred}**. "
                          f"Model mendeteksi pola yang lebih kompleks dari sekadar kata kunci.")

    if lex_matched:
        total_matched = sum(len(v) for v in lex_matched.values())
        if total_matched > 0:
            detail_kata = []
            for emosi, kata_list in lex_matched.items():
                for k in kata_list:
                    detail_kata.append(f"'{k['kata']}' -> {emosi} (skor {k['skor']})")
            bagian.append(f"Kata kunci leksikon yang terdeteksi ({total_matched} kata):")
            bagian.append("; ".join(detail_kata[:15]))

    skor_lex = lexicon_analysis['emotion_scores']
    skor_pos = skor_lex.get('SENANG', 0) + skor_lex.get('CINTA', 0)
    skor_neg = skor_lex.get('SEDIH', 0) + skor_lex.get('MARAH', 0) + skor_lex.get('TAKUT', 0) + skor_lex.get('JIJIK', 0)
    if skor_pos > 0 or skor_neg > 0:
        bagian.append(f"Total skor: POSITIF={skor_pos}, NEGATIF={skor_neg} -> Sentimen: **{lexicon_sentimen}**")

    if tokens_info['tidak_dikenali']:
        bagian.append(f"Kata tidak dikenal model ({tokens_info['jumlah_tidak_dikenali']}): "
                      f"{', '.join(tokens_info['tidak_dikenali'][:10])}")

    if tokens_info['dikenali']:
        bagian.append(f"Kata dikenal model ({tokens_info['jumlah_dikenali']}): "
                      f"{', '.join(tokens_info['dikenali'][:15])}")

    return "\n\n".join(bagian)


def analisis_lengkap(text, predictor_result, tokens, word_index, vocab_size, lexicon):
    lex = analisis_lexicon(text, lexicon)
    model = analisis_model(predictor_result, tokens, word_index, vocab_size)
    sentimen_lex = lex['sentimen']['hasil']
    penjelasan = buat_penjelasan(text, lex, model, sentimen_lex, predictor_result['label'])

    prob_dict = predictor_result['probabilities']
    emosi_urut = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)

    return {
        'lexicon': lex,
        'model': model,
        'penjelasan': penjelasan,
        'emosi_urut': [{'label': k, 'prob': v} for k, v in emosi_urut],
        'sentimen_leksikon': sentimen_lex
    }
