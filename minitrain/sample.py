"""Generate a short continuation using a committed DDP checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .checkpoint import load_file
from .data import read_manifest
from .model import ModelConfig, Transformer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--new-tokens", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.new_tokens <= 0 or args.top_k <= 0 or args.temperature < 0:
        parser.error("Token counts must be positive and temperature must be nonnegative")

    spec = json.loads((args.checkpoint / "commit.json").read_text(encoding="utf-8"))["signature"]
    if spec["parallel"] != "ddp":
        parser.error("Sampling expects a DDP checkpoint")
    manifest, digest = read_manifest(args.data)
    if digest != spec["data_sha256"]:
        parser.error("The data and tokenizer must match the training checkpoint")
    config = ModelConfig(**spec["model"])
    tokenizer = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    device = torch.device(args.device)
    model = Transformer(config).to(device).eval()
    model.load_state_dict(load_file(args.checkpoint / "rank-00.pt")["model"])
    random = torch.Generator(device=device).manual_seed(args.seed)

    eos = manifest["eos_id"]
    ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids or [eos]
    for _ in range(args.new_tokens):
        context = torch.tensor([ids[-config.sequence_length:]], device=device)
        logits = model(context, last_token_only=True)[0, 0]
        if args.temperature == 0:
            token = int(logits.argmax())
        else:
            values, choices = logits.topk(min(args.top_k, config.vocab_size))
            index = torch.multinomial((values / args.temperature).softmax(dim=0), 1, generator=random)
            token = int(choices[index].item())
        if token == eos:
            break
        ids.append(token)
    print(tokenizer.decode(ids))


if __name__ == "__main__":
    main()
