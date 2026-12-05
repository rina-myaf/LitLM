
import argparse

import torch
from tokenizers import Tokenizer

from config.model_config import ModelConfig
from model.language_model import LiteraryTransformer


def generate(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens=300,
    temperature=0.8,
    top_k=40,
):
    model.eval()

    continue_id = tokenizer.token_to_id("[CONTINUE]")
    eos_id = tokenizer.token_to_id("[EOS]")

    if continue_id is None:
        raise ValueError("[CONTINUE] token not found")

    # Формируем запрос с маркером продолжения.
    prompt_ids = tokenizer.encode(prompt).ids

    input_ids = [continue_id] + prompt_ids

    generated = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=device,
    )

    with torch.no_grad():
        for _ in range(max_new_tokens):

            context = generated[:, -ModelConfig.max_seq_len:]

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(
                    device.type == "cuda"
                    and torch.cuda.is_bf16_supported()
                ),
            ):
                logits, _ = model(context)

            logits = logits[:, -1, :]
            logits = logits / max(temperature, 1e-5)

            if top_k is not None:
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

            if next_token.item() == eos_id:
                break

    # Убираем служебный маркер из отображаемого текста.
    result_ids = generated[0].tolist()

    result_ids = [
        token for token in result_ids
        if token != continue_id
    ]

    return tokenizer.decode(result_ids)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prompt",
        type=str,
        default="Он остановился у окна и долго смотрел на улицу.",
    )

    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = Tokenizer.from_file(
        "data/tokenizer/tokenizer.json"
    )

    model = LiteraryTransformer(ModelConfig()).to(device)

    checkpoint = torch.load(
        "checkpoints/sft/best.pt",
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model"])

    print("Checkpoint step:", checkpoint["step"])
    print("SFT validation loss:", checkpoint["best_val_loss"])

    print("\n" + "=" * 60)
    print("SFT — ПРОДОЛЖЕНИЕ ТЕКСТА")
    print("=" * 60)

    result = generate(
        model,
        tokenizer,
        args.prompt,
        device,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    print("\n" + result)


if __name__ == "__main__":
    main()
