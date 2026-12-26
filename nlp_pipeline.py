import pandas as pd
import spacy
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess

from db import ROOT

CORPUS_PATH = ROOT / "data" / "curriculum_corpus.txt"
DATA_PATH = ROOT / "data" / "sprints_learner_data_clean.csv"
MODEL_PATH = ROOT / "models" / "word2vec.model"
VECTORS_PATH = ROOT / "data" / "processed_embeddings.bin"
MODULES = ["Python", "pandas", "Matplotlib", "SQL", "machine learning",
           "deep learning", "PyTorch", "LSTM", "NLP", "spaCy", "Word2Vec", "n8n"]


def build_ner():
    """spaCy pipeline with custom curriculum module entities."""
    nlp = spacy.load("en_core_web_sm")
    ruler = nlp.add_pipe("entity_ruler", before="ner",
                         config={"phrase_matcher_attr": "LOWER"})
    ruler.add_patterns([{"label": "MODULE", "pattern": m} for m in MODULES])
    return nlp


def extract_entities(nlp, text):
    return [(e.text, e.label_) for e in nlp(text).ents
            if e.label_ in ("MODULE", "DATE")]


def train_word2vec(sentences):
    return Word2Vec(sentences, vector_size=50, window=4, min_count=1,
                    sg=1, epochs=100, seed=42, workers=1)


if __name__ == "__main__":
    nlp = build_ner()
    feedback = pd.read_csv(DATA_PATH)["forum_feedback_text"]
    examples = list(feedback.head(5))
    examples.append("I missed the SQL quiz on 12 December and the LSTM lab yesterday.")
    for text in examples:
        print(text, "->", extract_entities(nlp, text))

    lines = CORPUS_PATH.read_text(encoding="utf-8").splitlines()
    sentences = [simple_preprocess(line) for line in lines + list(feedback)]
    model = train_word2vec(sentences)
    model.save(str(MODEL_PATH))
    model.wv.save_word2vec_format(str(VECTORS_PATH), binary=True)
    print("Similar to 'sql':", model.wv.most_similar("sql", topn=3))
MODULES = [
    "Python",
    "pandas",
    "Matplotlib",
    "SQL",
    "machine learning",
    "deep learning",
    "PyTorch",
    "LSTM",
    "NLP",
    "spaCy",
    "Word2Vec",
    "n8n",
    "gradient descent"
]