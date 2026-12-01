# Topic Modelling of 11,000 News Posts with LDA (and BERTopic)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Annakhani-DDS/newsgroups-topic-modeling-lda/blob/main/Newsgroups_Topic_Modeling_LDA.ipynb)

Unsupervised discovery of topics in 11,314 newsgroup posts with Latent Dirichlet Allocation (gensim), checked against the real newsgroup labels and compared with BERTopic, plus an optional interactive pyLDAvis topic map.

## Pipeline

1. Clean the text: remove e-mail addresses, line breaks and quotes.
2. Tokenise, remove stop words, and build bigrams and trigrams.
3. Lemmatise with spaCy, keeping nouns, adjectives, verbs and adverbs.
4. Build a dictionary and bag-of-words corpus, then train LDA.
5. Evaluate with **C_v coherence** (do a topic's top words belong together?) and **NMI** against the 20 real newsgroups (do topics match real subjects?).

## Results

### Choosing the number of topics K (3 random seeds per K, 3 passes)

| K | Mean coherence ± std | Original single run (seed 100) |
|---|---|---|
| 5 | 0.505 ± 0.021 | 0.493 |
| **10** | **0.543 ± 0.035** | 0.504 |
| 15 | 0.510 ± 0.026 | 0.518 |
| 20 | 0.494 ± 0.017 | 0.505 |
| 25 | 0.458 ± 0.021 | 0.473 |
| 30 | 0.444 ± 0.013 | – |

**Chosen K = 10.** The original single-run sweep suggested K = 15, but that was luck: the spread between seeds (std 0.013–0.035) is as large as the gaps between K = 5, 10 and 15. K ≥ 20 is clearly worse.

### Before → after

| Model | Topics | Coherence (C_v) | NMI with real newsgroups |
|---|---|---|---|
| Original main model: LDA, K = 20 | 20 | 0.504 | 0.168 |
| **Improved LDA: K = 10**, alpha auto, 10 passes | 10 | 0.502 | **0.320** |
| BERTopic (MiniLM embeddings), reduced to 10 topics | 10 + outliers | **0.630** | **0.390** |

- **Coherence did not improve** with the new K (0.504 → 0.502), but the topics match the real newsgroups almost **twice as well** (NMI 0.168 → 0.320).
- **Tuning alpha, eta and passes changed almost nothing** (mean coherence 0.528–0.529 for all settings; `eta='auto'` gave exactly the same result as the default).
- **Clean topics** include politics and the Middle East, medicine, encryption and space; one topic is generic conversation, and one is noise from encoded file attachments, so better cleaning is a clear next step.
- **BERTopic** scores higher on both measures but puts **30% of posts in an "outlier" topic**, and its coherence is computed only on its topic words that are in LDA's dictionary, so the comparison is not perfectly like-for-like.
- The original README called the main model K = 10; the notebook's main model actually uses **K = 20**. Both are shown above.

## Run it

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook Newsgroups_Topic_Modeling_LDA.ipynb
```

The dataset downloads automatically. A full run takes about 25 minutes on a 2-core CPU (the seed sweep and BERTopic's embeddings are the slow parts; a Colab GPU makes BERTopic much faster). pyLDAvis is optional: if it fails to install or run, the notebook skips the interactive map and continues.

---
Course project, AASD 4004 Machine Learning II, George Brown Polytechnic (Fall 2026). Author: Farideh (Anna) Khani, DDS.
