
import pandas as pd
from gensim.models import Word2Vec, FastText
from gensim.utils import simple_preprocess

from db import ROOT
from nlp_pipeline import (
    CORPUS_PATH,
    DATA_PATH,
    MODEL_PATH,
    build_ner
)

FASTTEXT_PATH = ROOT / "models" / "fasttext.model"

# 20 manually labelled test sentences
TEST_CASES = [
    ("I need help with Python loops.", {"python"}),
    ("The PANDAS assignment is confusing.", {"pandas"}),
    ("Please explain SQL joins.", {"sql"}),
    ("Our Matplotlib chart looks wrong.", {"matplotlib"}),
    ("The machine learning lecture was difficult.", {"machine learning"}),
    ("I missed the deep learning session.", {"deep learning"}),
    ("PyTorch tensors are new to me.", {"pytorch"}),
    ("The LSTM forget gate is confusing.", {"lstm"}),
    ("Can you explain NLP preprocessing?", {"nlp"}),
    ("spaCy entity recognition needs review.", {"spacy"}),
    ("Word2Vec embeddings are small.", {"word2vec"}),
    ("The n8n workflow failed.", {"n8n"}),
    ("Gradient descent is hard to understand.", {"gradient descent"}),
    ("We used Python and pandas today.", {"python", "pandas"}),
    ("SQL and Matplotlib were in the same module.", {"sql", "matplotlib"}),
    ("The PyTorch LSTM lab starts today.", {"pytorch", "lstm"}),
    ("I need help with the assignment.", set()),
    ("The lecture was too fast.", set()),
    ("I feel lost and may quit.", set()),
    ("Can someone share the notes?", set())
]


def evaluate_ner():
    nlp = build_ner()

    correct = 0
    tp = fp = fn = 0

    print("\n=== spaCy NER Evaluation ===")

    for sentence, gold in TEST_CASES:
        doc = nlp(sentence)

        predicted = {
            ent.text.casefold()
            for ent in doc.ents
            if ent.label_ == "MODULE"
        }

        gold = {item.casefold() for item in gold}

        if predicted == gold:
            correct += 1

        tp += len(predicted & gold)
        fp += len(predicted - gold)
        fn += len(gold - predicted)

        print("Sentence:", sentence)
        print("Expected:", gold)
        print("Predicted:", predicted)
        print("---")

    accuracy = correct / len(TEST_CASES)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print("\nSentence exact-match accuracy:", round(accuracy, 3))
    print("Entity precision:", round(precision, 3))
    print("Entity recall:", round(recall, 3))
    print("Entity F1:", round(f1, 3))

    return accuracy


def compare_embeddings():
    print("\n=== Word2Vec vs FastText ===")

    feedback = (
        pd.read_csv(DATA_PATH)["forum_feedback_text"]
        .dropna()
        .astype(str)
        .tolist()
    )

    lines = CORPUS_PATH.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    sentences = [
        simple_preprocess(line)
        for line in lines + feedback
        if line.strip()
    ]

    word2vec = Word2Vec.load(str(MODEL_PATH))

    fasttext = FastText(
        sentences,
        vector_size=50,
        window=4,
        min_count=1,
        sg=1,
        epochs=100,
        seed=42,
        workers=1
    )

    fasttext.save(str(FASTTEXT_PATH))

    for word in ["sql", "python", "pytorch", "lstm"]:
        print(f"\nWord: {word}")

        print(
            "Word2Vec:",
            word2vec.wv.most_similar(word, topn=3)
        )

        print(
            "FastText:",
            fasttext.wv.most_similar(word, topn=3)
        )

    print("\nFastText model saved to:", FASTTEXT_PATH)


if __name__ == "__main__":
    evaluate_ner()
    compare_embeddings()
