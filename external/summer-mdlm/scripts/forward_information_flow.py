"""Run from the summer snapshot. Only trusted local HF checkpoint code is supported."""
import argparse
import csv
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SHA = "47149e73f7552f39ea9776dbe74d925d25237bcf2ed2e2ec03cdff9d51c82aa4"


def checkpoint(path):
    file = path / "model.safetensors"
    message = ("Install the real kuleshov-group/mdlm-owt model.safetensors at "
               f"{file} (678522728 bytes, SHA256 {SHA}). LFS pointers cannot run.")
    if not file.is_file() or file.stat().st_size != 678522728:
        raise SystemExit(message)
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA:
        raise SystemExit(message)
    config = json.loads((path / "config.json").read_text())
    if config["_name_or_path"] != "kuleshov-group/mdlm-owt" or config["time_conditioning"]:
        raise SystemExit("Use the archived mdlm-owt config")
    return config


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    path = args.checkpoint.resolve()
    hf = checkpoint(path)
    import torch
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise SystemExit("Expose one BF16-capable GPU via CUDA_VISIBLE_DEVICES")
    import hydra
    import main as summer
    import dataloader
    from omegaconf import OmegaConf
    from scripts.forward_trace_helpers import experiment
    from scripts.forward_trace_plots import plots

    torch.manual_seed(args.seed)
    with hydra.initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        cfg = hydra.compose(config_name="config", overrides=[
            "mode=ppl_eval", "backbone=hf_dit", "data=openwebtext-split",
            "loader.global_batch_size=1", "loader.num_workers=0", "training.ema=0",
            "eval.gen_ppl_eval_model_name_or_path=gpt2", f"seed={args.seed}"])
    cfg.eval.checkpoint_path = str(path)
    cfg.data.cache_dir = str(args.cache_dir.resolve())
    tokenizer = dataloader.get_tokenizer(cfg)
    model = summer._load_from_checkpoint(cfg, tokenizer).eval()
    blocks = model.backbone.backbone.blocks
    sigma = torch.full((1, 1), args.sigma, device="cuda")
    if len(blocks) != 12 or model._process_sigma(sigma).item() != 0:
        raise RuntimeError("Expected 12 blocks and disabled time conditioning")
    if args.owt_cache:
        loader = cached_documents(args, tokenizer, dataloader)
    else:
        _, loader = dataloader.get_dataloaders(cfg, tokenizer, skip_train=True, valid_seed=args.seed)
    metadata = dict(snapshot="mdlm-optimization-mdlm_opt.zip", checkpoint=hf["_name_or_path"],
                    sha256=SHA, hf_config=hf, config=OmegaConf.to_container(cfg, resolve=True),
                    gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                    dtype=str(next(model.parameters()).dtype), autocast="backbone bfloat16",
                    versions={k: version(k) for k in ("torch", "flash-attn", "transformers",
                                                      "hydra-core", "datasets", "lightning")},
                    seed=args.seed, sigma=sigma.item(), effective_sigma=0, split="OpenWebText train[-100000:]",
                    teacher_forced_single_reveal=True, mask_fraction=args.mask_fraction,
                    selection="CPU randperm valid positions, seed + example_id, round(n*f) masks, reveal first",
                    layers=args.layers, num_examples=args.num_examples, tolerance=1e-5)
    batches = iter(loader)
    samples = [next(batches) for _ in range(args.num_examples)]
    if args.owt_cache:
        metadata.update(cache=args.owt_cache.name, document_indices=[b["document"] for b in samples],
                        sampling="Seeded final validation shard, documents with >=1022 tokens")
    if args.lengths:
        metadata.update(lengths=args.lengths, selection="Seed + example, permute each suffix, mask to round(n*f), first reveal excludes BOS")
    for length in args.lengths or [1024]:
        out = args.output_dir / str(length) if args.lengths else args.output_dir
        if args.lengths and (out / "summary.json").exists():
            raise SystemExit(f"Existing run at {out}. Choose a fresh output directory.")
        measure(args, samples, model, blocks, sigma, tokenizer, dict(metadata, length=length), out, length)


def cached_documents(args, tokenizer, dataloader):
    import datasets
    import torch
    folder = args.owt_cache
    spec = json.loads((folder / "dataset_info.json").read_text())
    train = spec["splits"]["train"]
    shards = train["shard_lengths"]
    if spec["dataset_name"] != "openwebtext" or shards[-1] > 100000:
        raise ValueError("Expected a final shard within the OpenWebText validation split")
    file = folder / f"openwebtext-train-{len(shards)-1:05}-of-{len(shards):05}.arrow"
    ds = datasets.Dataset.from_file(str(file))
    if len(ds) != shards[-1]:
        raise ValueError("Unexpected shard length")
    for idx in torch.randperm(len(ds), generator=torch.Generator().manual_seed(args.seed)).tolist():
        ids = tokenizer.encode(ds[idx]["text"], add_special_tokens=False, truncation=True, max_length=1022)
        if len(ids) < 1022:
            continue
        wrapped = dataloader._group_texts({"input_ids":[ids]}, 1024, tokenizer.bos_token_id, tokenizer.eos_token_id)
        yield dict(input_ids=torch.tensor(wrapped["input_ids"]), document=train["num_examples"]-len(ds)+idx)


def measure(args, samples, model, blocks, sigma, tokenizer, metadata, out, length):
    import torch
    from scripts.forward_trace_helpers import experiment, prefix_order
    from scripts.forward_trace_plots import plots
    out.mkdir(parents=True, exist_ok=True)
    summary = out / "summary.json"
    if summary.exists():
        raise SystemExit("Choose a new output directory to preserve the previous summary")
    rows, examples = [], []
    for i, batch in enumerate(samples):
        print(f"Measuring length {length}, example {i+1}", flush=True)
        ids = batch["input_ids"].cuda()
        valid = batch.get("attention_mask", torch.ones_like(ids)).bool().cuda()
        if ids.shape != (1, 1024) or not valid.all():
            raise ValueError("Expected one full wrapped validation sequence")
        order = prefix_order(args.lengths, args.mask_fraction, args.seed+i) if args.lengths else None
        ids = ids[:, :length]
        trace, info = experiment(model, blocks, ids, valid[:, :length], sigma, args.mask_fraction,
                                 args.seed+i, args.layers, i, out, order)
        info["length"] = length
        for row in trace + info["patches"]:
            row["length"] = length
        info["input_ids"] = ids[0].tolist()
        info["labels"] = [tokenizer.decode([t]) if group != "masked" else "[MASK]"
                          for t, group in zip(info["input_ids"], info["groups"])]
        for result in [info["reveal"], *info["patches"]]:
            result["words"] = [tokenizer.decode([t]) for t in result["top1"]]
        info["before_words"] = [tokenizer.decode([t]) for t in info["before_top1"]]
        examples.append(info)
        rows.extend(trace)
    patches = [{k: v for k, v in p.items() if not isinstance(v, list)}
               for e in examples for p in e["patches"]]
    write_csv(out / "trace_rows.csv", rows)
    write_csv(out / "patch_rows.csv", patches)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    plots(out, rows, examples)
    def aggregate(results):
        return dict(n_masked_eval=sum(r["n_masked_eval"] for r in results),
                    mean_per_example_kl=mean(r["output_kl"] for r in results),
                    top1_changes=sum(r["top1_disagreement"] for r in results))
    data = dict(metadata=metadata, examples=examples, failed_controls=[],
                reveal=aggregate([e["reveal"] for e in examples]),
                patches={l: aggregate([p for p in patches if p["layer"] == l]) for l in args.layers})
    summary.write_text(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--num-examples", type=int, default=3)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--sigma", type=float, default=0.69314718)
    p.add_argument("--mask-fraction", type=float, default=.5)
    p.add_argument("--patch-layers", default="0,5,11")
    p.add_argument("--cache-dir", type=Path, default=Path("data"))
    p.add_argument("--output-dir", type=Path, default=ROOT.parents[1] / "results/forward_information_flow")
    p.add_argument("--owt-cache", type=Path, help="Prepared OpenWebText Arrow dataset directory")
    p.add_argument("--lengths", type=lambda s: list(map(int, s.split(","))))
    args = p.parse_args()
    if args.lengths and (args.lengths != sorted(set(args.lengths)) or args.lengths[-1] > 1024
                         or round(args.lengths[0]*args.mask_fraction) < 2):
        p.error("Use increasing lengths through 1024 with at least two initial masks")
    args.layers = sorted({11, *map(int, args.patch_layers.split(","))})
    if not (0 < args.mask_fraction <= 1 and 0 < args.sigma < 1e6 and args.num_examples > 0
            and 0 <= min(args.layers) and max(args.layers) <= 11):
        p.error("Check mask fraction, sigma, count and patch indices (0..11)")
    run(args)

