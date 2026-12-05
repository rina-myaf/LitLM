
import argparse

import torch
from tokenizers import Tokenizer

from config.model_config import ModelConfig
from model.language_model import LiteraryTransformer


GENRES = [
    "психологическая проза",
    "социальная проза",
    "юмористическая проза",
    "философская проза",
    "историческая проза",
]


def generate(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens=300,
    temperature=0.7,
    top_k=30,
    repetition_penalty=1.15,
    no_repeat_ngram_size=3,
    mode="continue",
    genre=None,
):
    model.eval()

    prefix_length = 0

    if mode == "scene":
        prompt = (
            "Напиши литературную сцену на основе следующего описания.\n"
            + prompt
            + "\nНачало сцены:\n"
        )

    elif mode == "genre":
        if genre not in GENRES:
            raise ValueError(f"Неизвестный жанр: {genre}")

        genre_prefix = f"[GENRE] {genre}\n"
        prefix_ids = tokenizer.encode(genre_prefix).ids
        prefix_length = len(prefix_ids)

        prompt = genre_prefix + prompt

    elif mode == "continue":
        pass

    else:
        raise ValueError(f"Неизвестный режим: {mode}")

    input_ids = tokenizer.encode(prompt).ids

    if not input_ids:
        raise ValueError("Пустой промпт")

    generated = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=device,
    )

    eos_id = tokenizer.token_to_id("[EOS]")

    with torch.no_grad():
        for _ in range(max_new_tokens):
            context = generated[:, -ModelConfig.max_seq_len:]

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=device.type == "cuda"
                and torch.cuda.is_bf16_supported(),
            ):
                logits, _ = model(context)

            logits = logits[:, -1, :].float()

            if repetition_penalty > 1.0:
                recent_tokens = generated[0, -128:].unique()

                for token_id in recent_tokens:
                    score = logits[0, token_id]

                    if score < 0:
                        logits[0, token_id] = score * repetition_penalty
                    else:
                        logits[0, token_id] = score / repetition_penalty

            if no_repeat_ngram_size > 0:
                tokens = generated[0].tolist()
                n = no_repeat_ngram_size

                if len(tokens) >= n - 1:
                    prefix = tokens[-(n - 1):]
                    banned = set()

                    for i in range(len(tokens) - n + 1):
                        if tokens[i:i + n - 1] == prefix:
                            banned.add(tokens[i + n - 1])

                    if banned:
                        logits[0, list(banned)] = float("-inf")

            logits = logits / max(temperature, 1e-5)

            if top_k is not None and top_k > 0:
                values, _ = torch.topk(
                    logits,
                    min(top_k, logits.size(-1)),
                )
                logits[logits < values[:, [-1]]] = float("-inf")

            probabilities = torch.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities,
                num_samples=1,
            )

            generated = torch.cat(
                (generated, next_token),
                dim=1,
            )

            if eos_id is not None and next_token.item() == eos_id:
                break

    output_ids = generated[0].tolist()

    # В жанровом режиме убираем управляющий префикс,
    # но оставляем исходный текстовый prompt.
    if mode == "genre":
        output_ids = output_ids[prefix_length:]

    special_ids = {
        tokenizer.token_to_id("[SCENE]"),
        tokenizer.token_to_id("[CONTINUE]"),
        tokenizer.token_to_id("[GENRE]"),
        tokenizer.token_to_id("[EOS]"),
    }

    output_ids = [
        token for token in output_ids
        if token not in special_ids
    ]

    return tokenizer.decode(output_ids)


def main():
    parser = argparse.ArgumentParser(
        description="Русскоязычная литературная нейросеть"
    )

    parser.add_argument(
        "--mode",
        choices=["continue", "scene", "genre"],
        default="continue",
    )

    parser.add_argument(
        "--genre",
        choices=GENRES,
        default=None,
        help="Жанр для режима genre",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="Он остановился у окна и долго смотрел на улицу.",
    )

    parser.add_argument("--tokens", type=int, default=250)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--no-repeat-ngram", type=int, default=3)

    args = parser.parse_args()
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    if args.mode == "genre" and args.genre is None:
        parser.error("Для режима genre необходимо указать --genre")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = Tokenizer.from_file(
        "data/tokenizer/tokenizer.json"
    )

    model = LiteraryTransformer(ModelConfig()).to(device)

    checkpoint_path = (
        "checkpoints/genre/latest.pt"
        if args.mode == "genre"
        else "checkpoints/best.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model"])

    print("Checkpoint:", checkpoint_path)
    print("Checkpoint step:", checkpoint["step"])
    print("Validation loss:", checkpoint["best_val_loss"])
    print("Mode:", args.mode)

    if args.genre:
        print("Genre:", args.genre)

    print("Device:", device)

    print("\n" + "=" * 60)
    print("СГЕНЕРИРОВАННЫЙ ТЕКСТ")
    print("=" * 60)

    result = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        device=device,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram,
        mode=args.mode,
        genre=args.genre,
    )

    print(result)


if __name__ == "__main__":
    main()
