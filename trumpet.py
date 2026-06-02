#!/usr/bin/env python
# -*- coding: utf-8 -*-

# ====== LOG MUITO CEDO (antes de imports pesados) ======
print("🔧 [TOP] Iniciando trumpet.py (antes dos imports)...", flush=True)

import argparse
import json
import os
import re
import warnings
from typing import List, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm

# libs NLP utilitárias
from ftfy import fix_text
import emoji
from unidecode import unidecode
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import textstat

# spaCy (carrega modelo, senão fallback blank)
import spacy

# HF transformers (zero-shot); torch só para detectar GPU
import torch
from transformers import pipeline

warnings.filterwarnings("ignore", category=UserWarning)

# =========================
# Configuração de taxonomia
# =========================
EMOTIONS_PT2EN = {
    "Agressivo": "aggressive",
    "Alarmista": "alarmist",
    "Apreensivo": "anxious",
    "Otimista": "optimistic",
    "Pessimista": "pessimistic",
    "Conciliador": "conciliatory",
    "Triunfalista": "triumphalist",
}
EMOTIONS_EN_LIST = list(EMOTIONS_PT2EN.values())
EMOTIONS_EN2PT = {v: k for k, v in EMOTIONS_PT2EN.items()}

TOPICS_PT2EN = {
    "Emprego": "employment/labor",
    "Inflação": "inflation/prices",
    "Juros/Fed": "interest rates/fed",
    "Fiscal": "fiscal/deficit/taxes",
    "Geopolítica/China": "geopolitics/china",
    "Energia/Petróleo": "energy/oil",
    "Cripto/Regulação": "crypto/regulation",
    "Eleições/Institucional": "elections/institutions",
}
TOPICS_EN_LIST = list(TOPICS_PT2EN.values())
TOPICS_EN2PT = {v: k for k, v in TOPICS_PT2EN.items()}

# =========================
# Regras lexicais e pesos
# =========================
HEDGE_TERMS = r"\b(maybe|perhaps|might|could|uncertain|possib|talvez|incerto|pode ser|poderia)\b"
THREAT_TERMS = r"\b(ban|sanction|tariff|tariffs|war|attack|block|prohibit|indict|processar|banir|sanção|tarifa|guerra|atacar)\b"
CUT_TERMS = r"\b(cut|cuts|lower|reduce|slash|corte|cortes|reduzir|baixar)\b"
HIKE_TERMS = r"\b(hike|hikes|raise|raises|increase|aumentar|alta|subir)\b"
INFLA_UP_TERMS = r"\b(inflation.*(high|rising|out of control)|inflação.*(alta|subindo|descontrole))\b"
INFLA_DOWN_TERMS = r"\b(inflation.*(falling|down|cooling)|inflação.*(caindo|arrefecendo|descendo))\b"
PRO_USD_TERMS = r"\b(strong dollar|dólar forte|king dollar)\b"
CRYPTO_POS_TERMS = r"\b(bitcoin|btc|crypto|etf bitcoin|pro-crypto|cripto)\b"
CHINA_TERMS = r"\b(china|chinese|tariff|tariffs|sanction|china)\b"
FED_TERMS = r"\b(fed|powell|fomc|taxa de juros|juros)\b"

WEIGHTS = {
    "risk": {
        "alarmist": 0.50,
        "pessimistic": 0.40,
        "aggressive": 0.30,
        "optimistic": -0.30,
        "conciliatory": -0.20,
        "triumphalist": -0.10,
    },
    "usd_topic": {
        "interest rates/fed": 0.40,
        "geopolitics/china": 0.30,
        "employment/labor": 0.20,
        "inflation/prices": 0.20,
    },
    "real_yield_topic": {
        "inflation/prices": 0.60,
        "interest rates/fed": 0.40,
    },
    "threat_bonus": 0.20,
    "hedge_penalty": 0.10,
}

MAP_WEIGHTS = {
    "B3": {"risk": -0.80, "real": -0.20, "usd": 0.00},
    "DXY": {"risk": 0.30, "real": 0.00, "usd": 0.70},
    "GC": {"risk": 0.40, "real": -0.60, "usd": 0.00},
    "GLD": {"risk": 0.40, "real": -0.60, "usd": 0.00},
    "BTC": {"risk": -0.70, "real": 0.00, "usd": 0.00},  # + bônus cripto
}

TARGET_MAP = {
    "fed": ["fed", "federal reserve", "powell", "fomc"],
    "china": ["china", "chinese"],
    "democrats": ["democrats", "biden", "dems"],
    "media": ["cnn", "msnbc", "nyt", "washington post", "mídia", "imprensa"],
    "wall_street": ["wall street", "big banks", "goldman", "jpmorgan"],
    "justice": ["doj", "fbi", "supreme court", "scotus", "suprema corte"],
}

# =========================
# Utilidades gerais
# =========================
def clamp(x, lo=-1.0, hi=1.0):
    return float(max(lo, min(hi, x)))

def soft_norm(x, scale=3.0):
    return float(np.tanh(x / scale))

def clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = fix_text(s)
    s = s.replace("\r", " ").replace("\n", " ").strip()
    return re.sub(r"\s+", " ", s)

def upper_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    upp = sum(1 for ch in letters if ch.isupper())
    return upp / len(letters)

def all_caps_word_share(text: str) -> float:
    words = re.findall(r"[A-Za-zÀ-ÿ]{2,}", text)
    if not words:
        return 0.0
    caps = sum(1 for w in words if w.isupper() and len(w) >= 3)
    return caps / len(words)

def count_emojis(text: str) -> int:
    return sum(1 for ch in text if ch in emoji.EMOJI_DATA)

def detect_regex(text: str, pattern: str) -> int:
    return 1 if re.search(pattern, text, flags=re.IGNORECASE) else 0

def to_timezone(series: pd.Series, tz_from: str = None, tz_to: str = "America/Sao_Paulo"):
    s = pd.to_datetime(series, errors="coerce", utc=True)
    if tz_from:
        s = pd.to_datetime(series, errors="coerce").dt.tz_localize(
            tz_from, nonexistent="NaT", ambiguous="NaT"
        ).dt.tz_convert("UTC")
    return s.dt.tz_convert(tz_to)

# =========================
# Carregamento de modelos
# =========================
def load_spacy():
    try:
        nlp_en = spacy.load("en_core_web_sm")
    except Exception:
        nlp_en = spacy.blank("en")
    try:
        nlp_pt = spacy.load("pt_core_news_sm")
    except Exception:
        nlp_pt = spacy.blank("pt")
    return nlp_en, nlp_pt

def load_pipelines(device: int = -1):
    # modelo MNLI menor e rápido (inglês)
    model_name = "typeform/distilbert-base-uncased-mnli"
    zero_shot = pipeline("zero-shot-classification", model=model_name, device=device)
    vader = SentimentIntensityAnalyzer()
    return zero_shot, vader

# =========================
# Zero-shot multilabel
# =========================
def zero_shot_labels(texts: List[str], clf, candidate_labels: List[str],
                     hypothesis_template: str, multi_label: bool = True,
                     batch_size: int = 16) -> List[Dict[str, float]]:
    out = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Zero-shot"):
        batch = texts[i:i+batch_size]
        res = clf(
                    batch,
                    candidate_labels=candidate_labels,
                    hypothesis_template=hypothesis_template,
                    multi_label=multi_label,
                    truncation=True,         # <<< importante
                    max_length=128           # <<< importante (256 tbm é ok, mas 128 já acelera)
)

        if isinstance(res, dict):
            res = [res]
        for r in res:
            labels = r["labels"]
            scores = r["scores"]
            out.append({lab: float(score) for lab, score in zip(labels, scores)})
    return out

# =========================
# Targets (NER + dicionário)
# =========================
def detect_targets(text: str, nlp_en, nlp_pt) -> List[str]:
    targets = set()
    t_low = text.lower()
    for k, words in TARGET_MAP.items():
        if any(w in t_low for w in words):
            targets.add(k)
    for nlp in (nlp_en, nlp_pt):
        if not nlp.has_pipe("ner"):
            continue
        doc = nlp(text)
        for ent in doc.ents:
            if ent.label_ in ("ORG", "PERSON", "GPE"):
                targets.add(unidecode(ent.text).lower())
    return list(targets)[:10]

# =========================
# Scoring macro e sinais
# =========================
def emotion_score_risk(emoprob: Dict[str, float]) -> float:
    s = 0.0
    for en_label, w in WEIGHTS["risk"].items():
        s += w * emoprob.get(en_label, 0.0)
    return clamp(s * 2.0, -1.0, 1.0)

def topic_weighted(prob_dict: Dict[str, float], weight_map: Dict[str, float]) -> float:
    return sum(weight_map.get(k, 0.0) * prob_dict.get(k, 0.0) for k in weight_map.keys())

def compute_macro_scores(row: pd.Series) -> Dict[str, float]:
    text = row["CONTEUDO_CLEAN"]
    emo_probs_en: Dict[str, float] = row["EMO_PROBS_EN"]
    top_probs_en: Dict[str, float] = row["TOPIC_PROBS_EN"]

    risk = emotion_score_risk(emo_probs_en)
    threat = detect_regex(text, THREAT_TERMS)
    hedge = detect_regex(text, HEDGE_TERMS)
    risk += WEIGHTS["threat_bonus"] * threat
    risk -= WEIGHTS["hedge_penalty"] * hedge
    risk = clamp(risk)

    usd = topic_weighted(top_probs_en, WEIGHTS["usd_topic"])
    if detect_regex(text, PRO_USD_TERMS): usd += 0.2
    if detect_regex(text, CHINA_TERMS): usd += 0.1
    if detect_regex(text, CUT_TERMS) and detect_regex(text, FED_TERMS): usd -= 0.25
    if detect_regex(text, HIKE_TERMS) and detect_regex(text, FED_TERMS): usd += 0.25
    usd = clamp(usd)

    realy = topic_weighted(top_probs_en, WEIGHTS["real_yield_topic"])
    if detect_regex(text, INFLA_UP_TERMS): realy += 0.25
    if detect_regex(text, INFLA_DOWN_TERMS): realy -= 0.25
    if detect_regex(text, CUT_TERMS) and detect_regex(text, FED_TERMS): realy -= 0.20
    if detect_regex(text, HIKE_TERMS) and detect_regex(text, FED_TERMS): realy += 0.20
    realy = clamp(realy)

    return {"RiskScore": risk, "USDScore": usd, "RealYieldScore": realy}

def crypto_boost(text: str, topic_probs_en: Dict[str, float]) -> float:
    b = 0.0
    if detect_regex(text, CRYPTO_POS_TERMS): b += 0.5
    b += 0.5 * topic_probs_en.get("crypto/regulation", 0.0)
    return clamp(b)

def scores_to_signals(scores: Dict[str, float], text: str, topic_probs_en: Dict[str, float]) -> Dict[str, float]:
    risk, usd, realy = scores["RiskScore"], scores["USDScore"], scores["RealYieldScore"]
    sig = {}
    for asset, w in MAP_WEIGHTS.items():
        val = w["risk"] * risk + w["usd"] * usd + w["real"] * realy
        if asset == "BTC":
            val += 0.5 * crypto_boost(text, topic_probs_en)
        sig[asset] = clamp(soft_norm(val, scale=1.25))
    return sig

def direction_from_signal(x: float) -> str:
    if x > 0.15: return "LONG"
    if x < -0.15: return "SHORT"
    return "FLAT"

# =========================
# IO: leitura/salvamento
# =========================
def load_table(path: str, sheet=0) -> pd.DataFrame:
    print(f"📥 Lendo arquivo: {path}", flush=True)
    ext = os.path.splitext(path)[1].lower()

    def _strip_cols(df):
        # Remove BOM/lixo e normaliza espaços
        df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
        return df

    if ext == ".csv":
        # Encodings que vamos tentar (ordem importa: cp1252 resolve o 0xDA)
        encodings = ["cp1252", "latin-1", "utf-8-sig", "utf-8"]

        last_err = None
        for enc in encodings:
            try:
                # Ler a primeira linha manualmente com esse encoding
                with open(path, "r", encoding=enc, errors="strict") as f:
                    header_line = f.readline().strip()
                # Quebra cabeçalho por vírgula, limpando aspas
                headers_raw = [h.strip().strip('"').strip("'") for h in header_line.split(",")]
                headers_raw = [h.replace("\ufeff", "") for h in headers_raw]

                # Se a linha começou com vírgula, a 1ª célula será '' (coluna vazia)
                drop_first_blank = False
                if len(headers_raw) > 0 and headers_raw[0] == "":
                    drop_first_blank = True

                # Recarrega o CSV com nomes fixados e separador vírgula
                df = pd.read_csv(
                    path,
                    sep=",",
                    header=0,
                    names=headers_raw,
                    encoding=enc,
                    engine="python",
                    dtype=str  # evita quebra com tipos mistos
                )
                df = _strip_cols(df)

                # Drop da primeira coluna vazia se necessário
                if drop_first_blank and len(df.columns) > 0 and df.columns[0] == "":
                    df.drop(columns=[df.columns[0]], inplace=True)

                # Recuperação: se ainda veio tudo em uma coluna, tenta autodetect
                if df.shape[1] == 1 and "," in df.columns[0]:
                    df = pd.read_csv(path, engine="python", sep=None, encoding=enc, dtype=str)
                    df = _strip_cols(df)

                print(f"✅ CSV lido (encoding={enc}). Linhas: {len(df)} Colunas: {list(df.columns)}", flush=True)
                return df
            except Exception as e:
                last_err = e
                continue

        # Se nada deu certo, levanta o último erro
        raise last_err

    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
        df = _strip_cols(df)
        print(f"✅ Excel lido. Linhas: {len(df)} Colunas: {list(df.columns)}", flush=True)
        return df

    else:
        raise ValueError(f"Extensão não suportada: {ext}")

def save_table(df: pd.DataFrame, outpath: str):
    print(f"💾 Salvando CSV em: {outpath}", flush=True)
    df.to_csv(outpath, index=False, encoding="utf-8-sig")
    print("🏁 Concluído.", flush=True)

# =========================
# MAIN
# =========================
def main():
    parser = argparse.ArgumentParser(description="Classificar posts (emoção/tópico) e gerar sinais.")
    parser.add_argument("--infile", required=True, help="Caminho do CSV/XLSX de entrada")
    parser.add_argument("--sheet", default=0, help="Nome/índice da planilha se for Excel")
    parser.add_argument("--outfile", default="posts_enriquecidos.csv", help="CSV de saída")
    parser.add_argument("--tz_from", default=None, help="Timezone original (ex.: 'UTC')")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch para zero-shot")
    args = parser.parse_args()

    print("🚀 [MAIN] Iniciando pipeline", flush=True)

    # Carregar dados
    if not os.path.exists(args.infile):
        raise FileNotFoundError(f"Arquivo não encontrado: {args.infile}")
    df = load_table(args.infile, sheet=args.sheet)

    # Normalizar nomes de colunas
    rename_map = {c: str(c).upper().strip() for c in df.columns}
    df.rename(columns=rename_map, inplace=True)

    # Criar um dicionário "sem acento" para facilitar matching
    col_no_acc = {unidecode(k): k for k in df.columns}  # ex.: "CONTEUDO" -> "CONTEÚDO"

    # Aceitar CONTEÚDO / CONTEUDO (com e sem acento)
    conteudo_col = None
    for cand in ["CONTEÚDO", "CONTEUDO"]:
        if cand in df.columns:
            conteudo_col = cand
            break
    if not conteudo_col and "CONTEUDO" in col_no_acc:
        conteudo_col = col_no_acc["CONTEUDO"]

    if not conteudo_col:
        raise ValueError(f"Coluna de conteúdo não encontrada. Colunas lidas: {list(df.columns)}")

    # Padroniza a coluna de conteúdo com nome CONTEÚDO
    if conteudo_col != "CONTEÚDO":
        df.rename(columns={conteudo_col: "CONTEÚDO"}, inplace=True)

    # Limpeza de texto base
    df["CONTEUDO_CLEAN"] = df["CONTEÚDO"].astype(str).apply(clean_text)
    
    # Remover linhas onde CONTEÚDO está vazio ou nulo
    df = df.dropna(subset=["CONTEÚDO"])              # remove NaN
    df = df[df["CONTEÚDO"].astype(str).str.strip() != ""]  # remove strings vazias

    print(f"🧹 Linhas após limpeza: {len(df)}", flush=True)

    # Timezones (se existir CREATED_AT)
    if "CREATED_AT" in df.columns:
        try:
            df["DT_SAO_PAULO"] = to_timezone(df["CREATED_AT"], tz_from=args.tz_from, tz_to="America/Sao_Paulo")
            df["DT_NEW_YORK"] = to_timezone(df["CREATED_AT"], tz_from=args.tz_from, tz_to="America/New_York")
        except Exception:
            df["DT_SAO_PAULO"] = pd.NaT
            df["DT_NEW_YORK"] = pd.NaT
    else:
        df["DT_SAO_PAULO"] = pd.NaT
        df["DT_NEW_YORK"] = pd.NaT

    # Textos a classificar
    texts = df["CONTEUDO_CLEAN"].fillna("").tolist()

    # Modelos
    print("🧠 Carregando spaCy...", flush=True)
    nlp_en, nlp_pt = load_spacy()

    print("🤖 Carregando pipelines (zero-shot + sentimento)...", flush=True)
    device = 0 if torch.cuda.is_available() else -1
    zero_shot, vader = load_pipelines(device=device)

    # Classificação
    print("🏷️  Classificando EMOÇÕES (zero-shot)...", flush=True)
    emo_scores_list = zero_shot_labels(
        texts, clf=zero_shot, candidate_labels=EMOTIONS_EN_LIST,
        hypothesis_template="This text expresses {} emotion.",
        multi_label=True, batch_size=args.batch_size
    )

    print("🗂️  Classificando TÓPICOS (zero-shot)...", flush=True)
    topic_scores_list = zero_shot_labels(
        texts, clf=zero_shot, candidate_labels=TOPICS_EN_LIST,
        hypothesis_template="This text is about {}.",
        multi_label=True, batch_size=args.batch_size
    )

    # Converter dicts EN -> PT + top1
    emo_probs_en = emo_scores_list
    top_probs_en = topic_scores_list

    top_emotion_pt, top_emotion_prob = [], []
    top_topic_pt, top_topic_prob = [], []
    emo_probs_pt_col, topic_probs_pt_col = [], []

    for emod, topd in zip(emo_probs_en, top_probs_en):
        emod = {k: float(max(0.0, min(1.0, v))) for k, v in emod.items()}
        topd = {k: float(max(0.0, min(1.0, v))) for k, v in topd.items()}

        emod_pt = {EMOTIONS_EN2PT.get(k, k): v for k, v in emod.items()}
        topd_pt = {TOPICS_EN2PT.get(k, k): v for k, v in topd.items()}

        emo_probs_pt_col.append(json.dumps(emod_pt, ensure_ascii=False))
        topic_probs_pt_col.append(json.dumps(topd_pt, ensure_ascii=False))

        e1_en, e1_p = max(emod.items(), key=lambda kv: kv[1]) if emod else ("", 0.0)
        t1_en, t1_p = max(topd.items(), key=lambda kv: kv[1]) if topd else ("", 0.0)

        top_emotion_pt.append(EMOTIONS_EN2PT.get(e1_en, e1_en))
        top_emotion_prob.append(float(e1_p))
        top_topic_pt.append(TOPICS_EN2PT.get(t1_en, t1_en))
        top_topic_prob.append(float(t1_p))

    df["EMOCAO_TOP"] = top_emotion_pt
    df["EMOCAO_TOP_P"] = top_emotion_prob
    df["EMO_PROBS_PT"] = emo_probs_pt_col
    df["TOPICO_TOP"] = top_topic_pt
    df["TOPICO_TOP_P"] = top_topic_prob
    df["TOPIC_PROBS_PT"] = topic_probs_pt_col

    # Guardar também os dicts EN (p/ scoring)
    df["EMO_PROBS_EN"] = emo_probs_en
    df["TOPIC_PROBS_EN"] = top_probs_en

    # Features auxiliares
    print("🧩 Extraindo features...", flush=True)
    df["LEN_CHARS"] = df["CONTEUDO_CLEAN"].str.len()
    df["LEN_WORDS"] = df["CONTEUDO_CLEAN"].str.split().apply(lambda x: len(x) if isinstance(x, list) else 0)
    df["UPPER_RATIO"] = df["CONTEUDO_CLEAN"].apply(upper_ratio)
    df["ALLCAPS_SHARE"] = df["CONTEUDO_CLEAN"].apply(all_caps_word_share)
    df["EXCLAM"] = df["CONTEUDO_CLEAN"].str.count("!")
    df["QUEST"] = df["CONTEUDO_CLEAN"].str.count(r"\?")
    df["EMOJI_CT"] = df["CONTEUDO_CLEAN"].apply(count_emojis)
    df["HEDGE_FLAG"] = df["CONTEUDO_CLEAN"].apply(lambda s: detect_regex(s, HEDGE_TERMS))
    df["THREAT_FLAG"] = df["CONTEUDO_CLEAN"].apply(lambda s: detect_regex(s, THREAT_TERMS))
    df["SENT_VADER"] = df["CONTEUDO_CLEAN"].apply(lambda s: vader.polarity_scores(s)["compound"])

    def safe_readability(s):
        try:
            return textstat.flesch_reading_ease(s)
        except Exception:
            return np.nan
    df["READ_EASE"] = df["CONTEUDO_CLEAN"].apply(safe_readability)

    # Targets
    print("🎯 Detectando alvos...", flush=True)
    df["ALVOS"] = df["CONTEUDO_CLEAN"].apply(lambda s: json.dumps(detect_targets(s, nlp_en, nlp_pt), ensure_ascii=False))

    # Scores + sinais
    print("📈 Computando macro-scores e sinais...", flush=True)
    risks, usds, reals = [], [], []
    sig_b3, sig_dxy, sig_gc, sig_gld, sig_btc = [], [], [], [], []
    dir_b3, dir_dxy, dir_gc, dir_gld, dir_btc = [], [], [], [], []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Scoring"):
        sc = compute_macro_scores(row)
        risks.append(sc["RiskScore"])
        usds.append(sc["USDScore"])
        reals.append(sc["RealYieldScore"])

        sig = scores_to_signals(sc, row["CONTEUDO_CLEAN"], row["TOPIC_PROBS_EN"])
        sig_b3.append(sig["B3"]); dir_b3.append(direction_from_signal(sig["B3"]))
        sig_dxy.append(sig["DXY"]); dir_dxy.append(direction_from_signal(sig["DXY"]))
        sig_gc.append(sig["GC"]); dir_gc.append(direction_from_signal(sig["GC"]))
        sig_gld.append(sig["GLD"]); dir_gld.append(direction_from_signal(sig["GLD"]))
        sig_btc.append(sig["BTC"]); dir_btc.append(direction_from_signal(sig["BTC"]))

    df["RiskScore"] = risks
    df["USDScore"] = usds
    df["RealYieldScore"] = reals
    df["SIG_B3"] = sig_b3
    df["SIG_DXY"] = sig_dxy
    df["SIG_GC"] = sig_gc
    df["SIG_GLD"] = sig_gld
    df["SIG_BTC"] = sig_btc
    df["DIR_B3"] = dir_b3
    df["DIR_DXY"] = dir_dxy
    df["DIR_GC"] = dir_gc
    df["DIR_GLD"] = dir_gld
    df["DIR_BTC"] = dir_btc

    # Confiança/eligibilidade simples
    df["EMO_INTENSITY"] = df["EMOCAO_TOP_P"]
    df["TOPIC_CONF"] = df["TOPICO_TOP_P"]
    df["CONF_GERAL"] = 0.6 * df["EMOCAO_TOP_P"] + 0.4 * df["TOPICO_TOP_P"]
    df["TRADE_ELIGIBLE"] = ((df["CONF_GERAL"] >= 0.6) & (df["EMO_INTENSITY"] >= 0.5)).astype(int)

    # Persistir
    save_table(df, args.outfile)

def _run_main():
    import traceback, sys
    try:
        print("🚀 [BOOT] Entrando no main()", flush=True)
        main()
        print("✅ [BOOT] Finalizado sem exceção", flush=True)
    except SystemExit as e:
        print(f"ℹ️ [BOOT] SystemExit: {e}", flush=True)
        raise
    except Exception as e:
        print("💥 [BOOT] Exceção capturada:", e, flush=True)
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    _run_main()
