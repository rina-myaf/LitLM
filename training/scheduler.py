
import math


def get_lr(step, config):
    if step < config.warmup_steps:
        return config.learning_rate * (
            (step + 1) / config.warmup_steps
        )

    decay_steps = config.max_steps - config.warmup_steps

    progress = (
        step - config.warmup_steps
    ) / decay_steps

    progress = min(max(progress, 0.0), 1.0)

    cosine = 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )

    return (
        config.min_learning_rate
        + cosine * (
            config.learning_rate
            - config.min_learning_rate
        )
    )
