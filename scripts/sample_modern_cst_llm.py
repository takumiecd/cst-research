"""Autoregressive token sampling from a ModernAllCSTLLM checkpoint.

Accepts prompts as JSON lists of GPT-2 token IDs (so no tokenizer dependency is
required on compute nodes) and writes generated token IDs to JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scripts.modern_cst_llm import ModelConfig, ModernAllCSTLLM


@torch.no_grad()
def generate_ids(
    model: ModernAllCSTLLM,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_p: float = 0.9,
    device: str = "cuda",
) -> list[int]:
    model.eval()
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    max_ctx = int(model.cfg.max_seq_len)
    for _ in range(max_new_tokens):
        ctx = ids[:, -max_ctx:]
        logits, _ = model(ctx, targets=None, return_logits=True)
        next_logits = logits[0, -1, :].float()
        if temperature <= 0.0:
            next_id = int(next_logits.argmax().item())
        else:
            probs = torch.softmax(next_logits / temperature, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_probs, dim=-1)
                mask = (cum - sorted_probs) > top_p
                sorted_probs[mask] = 0.0
                sorted_probs.div_(sorted_probs.sum().clamp_min(1e-12))
                choice = torch.multinomial(sorted_probs, 1)
                next_id = int(sorted_idx[choice].item())
            else:
                next_id = int(torch.multinomial(probs, 1).item())
        ids = torch.cat([ids, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
    return [int(x) for x in ids[0].tolist()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--prompts-json", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    try:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=True)
    except Exception:
        ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    cfg_dict = dict(ckpt["config"])
    cfg_dict["grad_checkpoint"] = False
    cfg = ModelConfig(**cfg_dict)
    model = ModernAllCSTLLM(cfg, device=args.device).to(args.device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    prompts = json.loads(args.prompts_json.read_text())
    outputs = []
    for item in prompts:
        gen = generate_ids(
            model,
            item["token_ids"],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            device=args.device,
        )
        outputs.append({"name": item["name"], "prompt_len": len(item["token_ids"]), "token_ids": gen})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"ckpt": str(args.ckpt), "step": ckpt.get("step"), "outputs": outputs}, indent=2) + "\n")
    print("[SAMPLED]", len(outputs), "prompts ->", args.out, flush=True)


if __name__ == "__main__":
    main()
