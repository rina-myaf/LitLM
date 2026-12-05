
from config.train_config import TrainConfig
from training.scheduler import get_lr


def main():
    config = TrainConfig()

    test_steps = [
        0,
        100,
        299,
        300,
        1000,
        5000,
        9999,
        10000
    ]

    print("ПРОВЕРКА LEARNING RATE")
    print("=" * 45)

    for step in test_steps:
        lr = get_lr(step, config)
        print(f"Step {step:5d}: LR = {lr:.8f}")

    assert get_lr(0, config) > 0
    assert get_lr(299, config) <= config.learning_rate
    assert get_lr(10000, config) == config.min_learning_rate

    print("\nSCHEDULER TEST: SUCCESS")


if __name__ == "__main__":
    main()
