"""Confusion counts in true-row, predicted-column order."""


def classification_metrics(targets, predictions, classes):
    size = len(classes)
    matrix = [[0] * size for _ in classes]
    for actual, predicted in zip(targets, predictions, strict=True):
        if not (0 <= actual < size and 0 <= predicted < size):
            raise ValueError("Class index outside the recorded class order")
        matrix[actual][predicted] += 1
    per_class = {}
    for i, name in enumerate(classes):
        tp = matrix[i][i]
        support = sum(matrix[i])
        called = sum(row[i] for row in matrix)
        per_class[name] = {
            "support": support,
            "correct": tp,
            "precision": tp / called if called else None,
            "recall": tp / support if support else None,
            "f1": 2 * tp / (support + called) if support + called else None,
        }
    return {
        "class_order": list(classes),
        "confusion_matrix": matrix,
        "per_class": per_class,
    }
