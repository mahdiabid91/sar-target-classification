"""Expected training counts and confusion counts in true-row order."""


def expected_recurrent_training_samples(dataset_size, batch_size):
    """Count only the rows in full batches under the historical hybrid protocol."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Hybrid training requires a positive integer batch size")
    if dataset_size < batch_size:
        raise ValueError(
            f"Hybrid training requires at least one full batch of {batch_size} samples, "
            f"got {dataset_size}"
        )
    return dataset_size - dataset_size % batch_size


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
