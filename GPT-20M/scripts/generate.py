"""Write text with a trained model.

python scripts/generate.py --checkpoint checkpoints/run1/best.pt "Once upon"
"""

import argparse
from pathlib import Path

from gpt20m.generation import generate
from gpt20m.tokenizer import GPT2Tokenizer
from gpt20m.training import load_model, pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text.")
    parser.add_argument("prompt")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    tokenizer = GPT2Tokenizer()
    model = load_model(args.checkpoint, pick_device(args.device))
    new_ids = generate(
        model,
        tokenizer.encode(args.prompt),
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        eos_id=tokenizer.eot_token_id,
        seed=args.seed,
    )
    print(args.prompt + tokenizer.decode(new_ids))


if __name__ == "__main__":
    main()
