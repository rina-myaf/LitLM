
class ModelConfig:
    vocab_size = 8000

    d_model = 512
    n_layers = 8
    n_heads = 8
    d_ff = 2048

    max_seq_len = 512

    dropout = 0.1

    use_rope = True
    use_rmsnorm = True
    use_swiglu = True
    tie_weights = True

    batch_size = 4
    learning_rate = 3e-4
    weight_decay = 0.1
    max_grad_norm = 1.0
