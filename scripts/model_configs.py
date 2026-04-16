MODEL_CONFIGS = {
    "tiny": {
        "d_model": 128,
        "n_layers": 4,
        "n_heads": 4,
        "d_ff": 512,
    },
    "small": {
        "d_model": 192,
        "n_layers": 6,
        "n_heads": 6,
        "d_ff": 768,
    },
    "medium": {
        "d_model": 256,
        "n_layers": 8,
        "n_heads": 8,
        "d_ff": 1024,
    },
    "large": {
        "d_model": 384,
        "n_layers": 8,
        "n_heads": 8,
        "d_ff": 1536,
    },
    "xl": {
        "d_model": 512,
        "n_layers": 10,
        "n_heads": 8,
        "d_ff": 2048,
    },
}