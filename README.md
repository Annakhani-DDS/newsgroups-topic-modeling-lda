# Topic Modelling of 11,000 News Posts with LDA

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Annakhani-DDS/newsgroups-topic-modeling-lda/blob/main/Newsgroups_Topic_Modeling_LDA.ipynb)

Unsupervised discovery of topics in about 11,000 newsgroup posts with Latent Dirichlet Allocation (gensim), with an interactive pyLDAvis topic map.

## Pipeline

1. Clean the text: remove e-mail addresses, line breaks and quotes.
2. Tokenise, remove stop words, and build bigrams and trigrams.
3. Lemmatise with spaCy, keeping nouns, adjectives, verbs and adverbs.
4. Build a dictionary and bag-of-words corpus, then train LDA.
5. Evaluate with perplexity and **C_v coherence**, and compare different numbers of topics.

## Results

| Number of topics (K) | Coherence (C_v) |
|---|---|
| 5 | 0.493 |
| 10 (main model) | 0.504 |
| **15** | **0.518** |
| 20 | 0.505 |
| 25 | 0.473 |

Coherence peaks at K = 15, so a 15-topic model is the natural next version of the main model.

Many discovered topics match real newsgroups (sport, religion, computers, space, guns). Others blend several themes, because LDA finds patterns in which words occur together, not the original labels.

## Run it

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook Newsgroups_Topic_Modeling_LDA.ipynb
```

The dataset downloads automatically. A full run takes about 4 minutes.

---
Course project, AASD 4004 Machine Learning II, George Brown Polytechnic (Fall 2026). Author: Farideh (Anna) Khani, DDS.
