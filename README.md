# 📈 QuantAI · Trumpet — NLP de Sentimento e Risco em Notícias Financeiras

Pipeline de **Processamento de Linguagem Natural** que lê notícias e posts sobre mercado e produz **sinais quantitativos**: sentimento, emoção, tópico e um *threat level* (nível de risco) — pra apoiar decisão em aplicações quant/fintech.

A ideia central: texto de mercado carrega informação que o número ainda não capturou. O Trumpet transforma esse texto em features mensuráveis e direcionais (alta / neutro / baixa).

---

## 🎯 O que ele faz

A partir de uma base de notícias/posts, o pipeline:

1. **Limpa e normaliza** o texto (encoding, emojis, caps-lock, acentuação).
2. **Classifica emoção** (agressivo, otimista, pessimista, …) via *zero-shot* com Transformers.
3. **Classifica tópico** (inflação, Fed, China, cripto, …) também por zero-shot.
4. **Mede sentimento** com VADER e detecta **linguagem de incerteza** (hedge terms) por regex.
5. **Identifica alvos** (empresas/tickers) via NER (spaCy, PT + EN).
6. **Pondera por risco** e gera o sinal final + direção (`up` / `neutral` / `down`).

---

## 🧠 Como a pontuação é construída

```
texto bruto
   │  clean_text · upper_ratio · count_emojis · hedge regex
   ▼
features linguísticas
   │  zero-shot (emoção + tópico) · VADER · NER de alvos
   ▼
scores macro  ──►  emotion_score_risk · topic_weighted · crypto_boost
   ▼
sinal direcional  ──►  scores_to_signals · direction_from_signal
   ▼
saída: sentiment score + threat level + direção, por linha
```

Cada etapa é uma função isolada e testável em `trumpet.py` — fácil de auditar e ajustar os pesos.

---

## 🛠 Stack

`Python` · **spaCy** (NER PT/EN) · **Transformers** (classificação zero-shot) · **VADER** (sentiment) · **textstat** · **pandas / numpy** · **torch**

---

## ▶️ Como rodar

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download pt_core_news_sm
python -m spacy download en_core_web_sm

# processa uma base de entrada e gera a base com os sinais
python trumpet.py --input noticias.csv --output noticias_sinais.csv
```

> Rode `python trumpet.py --help` pra ver todas as opções (modelo, device/GPU, colunas).

---

## 📁 Sobre os dados

Os datasets usados no desenvolvimento (notícias financeiras) **não estão versionados** — são conteúdo de terceiros sujeito a direitos autorais. O repositório traz o **motor de processamento**; você aponta pra sua própria base com uma coluna de texto.

---

## 💡 Contexto

Projeto de estudo na interseção **finanças × NLP**, motivado pela pergunta: *dá pra medir o "humor" do mercado de forma sistemática a partir de texto, e usar isso como sinal?* Conecta conceitos de risco (beta, risco sistêmico), classificação estatística (erro tipo I vs tipo II em falsos sinais) e análise de sentimento aplicada.

---

*Desenvolvido por [Naif Mardine](https://github.com/naifmardine) — Administração @ FGV · finanças, dados e IA aplicada.*
