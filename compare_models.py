
import torch
from tokenizers import Tokenizer

from config.model_config import ModelConfig
from model.language_model import LiteraryTransformer


# ==========================================
# SETTINGS
# ==========================================

SEED = 42
MAX_NEW_TOKENS = 250
TEMPERATURE = 0.8
TOP_K = 40

CHECKPOINTS = {
    "BASE": "checkpoints/best.pt",
    "SFT": "checkpoints/sft/best.pt",
}

PROMPTS = [
    (
        "Короткий рассказ",
        "Вечером он вернулся домой и обнаружил, "
        "что дверь была открыта. В комнате горел свет, "
        "хотя он точно помнил, что выключил его перед уходом."
    ),
    (
        "Психологическая сцена",
        "Она долго молчала, глядя в окно. "
        "Наконец он спросил, почему она избегает его "
        "последние несколько дней."
    ),
    (
        "Литературное продолжение",
        "Старик сидел у камина и перечитывал старое письмо. "
        "За окном медленно темнело, а в доме стояла тишина."
    ),
]


# ==========================================
# GENERATION
# ==========================================

def set_seed(seed):
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate(
    model,
    tokenizer,
    prompt,
    device,
    add_continue_token=False,
):
    input_ids = tokenizer.encode(prompt).ids

    if add_continue_token:
        continue_id = tokenizer.token_to_id("[CONTINUE]")

        if continue_id is None:
            raise ValueError("[CONTINUE] token not found")

        input_ids = [continue_id] + input_ids

    generated = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=device,
    )

    eos_id = tokenizer.token_to_id("[EOS]")

    model.eval()

    with torch.no_grad():
        for _ in range(MAX_NEW_TOKENS):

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
            logits = logits / TEMPERATURE

            values, _ = torch.topk(
                logits,
                min(TOP_K, logits.size(-1)),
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

    result_ids = generated[0].tolist()

    if add_continue_token:
        result_ids = [
            token for token in result_ids
            if token != tokenizer.token_to_id("[CONTINUE]")
        ]

    return tokenizer.decode(result_ids)


# ==========================================
# LOAD MODEL
# ==========================================

def load_model(checkpoint_path, device):
    model = LiteraryTransformer(ModelConfig()).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model"])

    model.eval()

    return model


# ==========================================
# MAIN
# ==========================================

def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = Tokenizer.from_file(
        "data/tokenizer/tokenizer.json"
    )

    print("=" * 70)
    print("BASE MODEL vs SFT MODEL")
    print("=" * 70)

    print("Device:", device)
    print("Seed:", SEED)
    print("Temperature:", TEMPERATURE)
    print("Top-k:", TOP_K)
    print("New tokens:", MAX_NEW_TOKENS)

    models = {}

    for name, path in CHECKPOINTS.items():
        print(f"\nLoading {name}: {path}")

        models[name] = load_model(path, device)

    for prompt_name, prompt in PROMPTS:

        print("\n" + "=" * 70)
        print(prompt_name)
        print("=" * 70)

        print("\nPROMPT:")
        print(prompt)

        for name in ("BASE", "SFT"):

            # Одинаковая случайная последовательность
            # для обеих моделей на каждом запросе.
            set_seed(SEED)

            result = generate(
                model=models[name],
                tokenizer=tokenizer,
                prompt=prompt,
                device=device,
                add_continue_token=(name == "SFT"),
            )

            print("\n" + "-" * 70)
            print(name)
            print("-" * 70)
            print(result)

    print("\n" + "=" * 70)
    print("COMPARISON FINISHED")
    print("=" * 70)


if __name__ == "__main__":
    main()
