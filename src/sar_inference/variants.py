"""Architecture configurations of the three registered demonstration variants.

These are the model blocks of the registered seed-57 runs (the Strategy A fitting
configurations for C2-FP32 and L0-FP32, and the class-aware compact C2-P25-W
configuration). The parameter counts are those recorded in the published
footprint tables. They are used for the synthetic smoke test and as expected
values in tests; the loader itself trusts only the bundle manifest.
"""

REGISTERED_VARIANTS = {
    "C2-FP32": {
        "model": {
            "architecture": "TraditionalCNN",
            "in_channels": 1,
            "conv_channels": [64, 128, 128],
            "kernel_sizes": [12, 12, 12],
            "hidden_dims": [256, 128],
            "num_classes": 3,
        },
        "parameters": 3713091,
    },
    "C2-P25-W": {
        "model": {
            "architecture": "TraditionalCNN",
            "in_channels": 1,
            "conv_channels": [48, 96, 96],
            "kernel_sizes": [12, 12, 12],
            "hidden_dims": [256, 128],
            "num_classes": 3,
        },
        "parameters": 2129651,
    },
    "L0-FP32": {
        "model": {
            "architecture": "HybridCNNLSTM",
            "in_channels": 1,
            "conv_channels": [64, 64, 128],
            "kernel_sizes": [18, 18, 18],
            "lstm_hidden_size": 128,
            "dense_hidden_size": 128,
            "num_classes": 3,
            "dropout": 0.5,
        },
        "parameters": 6168579,
    },
}
