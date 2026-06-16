from transformers import pipeline

classifier = pipeline(
    "zero-shot-classification",
    model="typeform/distilbert-base-uncased-mnli"
)


def classify(text, labels):
    result = classifier(text, candidate_labels=labels)
    scores = dict(zip(result["labels"], [round(s, 4) for s in result["scores"]]))
    top_label = result["labels"][0]
    top_score = round(result["scores"][0], 4)
    return top_label, top_score, scores
