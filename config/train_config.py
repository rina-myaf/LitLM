
class TrainConfig:
    # Data
    train_path = "data/processed/tokenized/train.bin"
    validation_path = "data/processed/tokenized/validation.bin"

    # Sequence
    seq_len = 512

    # Batches
    batch_size = 4
    gradient_accumulation_steps = 4

    # Optimization
    learning_rate = 3e-4
    min_learning_rate = 3e-5
    weight_decay = 0.1
    max_grad_norm = 1.0

    # Training
    max_steps = 10000
    warmup_steps = 300
    log_interval = 10

    # Evaluation
    eval_interval = 250
    eval_batches = 50

    # Checkpoints
    checkpoint_dir = "checkpoints"
    save_interval = 500
    resume = True

    # Precision
    use_amp = True
    amp_dtype = "bfloat16"

    # DataLoader
    num_workers = 0

