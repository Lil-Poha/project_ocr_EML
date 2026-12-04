"""Shared CTC training, evaluation and single-line inference."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from .data.charset import Charset
from .data.dataset import HTRDataset, collate_fn, image_tensor
from .data.page import page_lines


def edit_distance(reference, prediction):
    row = list(range(len(prediction) + 1))
    for index, expected in enumerate(reference, 1):
        next_row = [index]
        for j, actual in enumerate(prediction, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (actual != expected)))
        row = next_row
    return row[-1]


def make_loader(args, split, image_config):
    dataset = HTRDataset(args.labels, args.charset, split, **image_config)
    if not len(dataset):
        raise ValueError(f"No examples for split {split!r} in {args.labels}")
    if args.limit:
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed))
        dataset = Subset(dataset, indices[:args.limit].tolist())
    return DataLoader(dataset, args.batch_size, shuffle=split == "train", collate_fn=collate_fn)


@torch.inference_mode()
def evaluate(model, loader, charset, device, reference_charset=None, report=None):
    model.eval()
    reference_charset = reference_charset or charset
    char_errors = word_errors = characters = words = 0
    dataset = loader.dataset
    paths = iter(dataset.dataset.df.path.iloc[dataset.indices] if isinstance(dataset, Subset)
                 else dataset.df.path) if report else None
    for images, targets, target_lengths, widths in loader:
        best_paths = model(images.to(device)).argmax(dim=-1).T.cpu()
        for path, width, target, size in zip(best_paths, model.output_lengths(widths), targets, target_lengths):
            expected = reference_charset.decode(target[:size].tolist())
            actual = charset.decode_ctc(path[:width].tolist())
            char_edits = edit_distance(expected, actual)
            word_edits = edit_distance(expected.split(), actual.split())
            char_errors += char_edits
            word_errors += word_edits
            if report:
                report.writerow((next(paths), expected, actual, char_edits, word_edits))
            characters += len(expected)
            words += len(expected.split())
    return char_errors / characters, word_errors / words


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def initialize_from_checkpoint(model_type, architecture, path, charset):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["architecture"] != architecture:
        raise ValueError(f"Checkpoint belongs to {checkpoint['architecture']} OCR")
    config = dict(checkpoint["model_config"], num_classes=len(charset))
    if architecture == "backbone":
        config["pretrained"] = False
    model = model_type(**config)
    original_charset = Charset(checkpoint["alphabet"])
    weights = checkpoint["state_dict"]
    head = model.fc.state_dict()
    with torch.no_grad():
        for new_index, char in enumerate(charset.itos):
            old_index = original_charset.stoi.get(char)
            if old_index is not None:
                head["weight"][new_index].copy_(weights["fc.weight"][old_index])
                head["bias"][new_index].copy_(weights["fc.bias"][old_index])
    model.load_state_dict(dict(weights, **{f"fc.{key}": value for key, value in head.items()}))
    print(f"Initialized from {path} (epoch={checkpoint['epoch']})", flush=True)
    return model, checkpoint["image_config"]


def train(model, args, charset, image_config, device):
    train_loader = make_loader(args, "train", image_config)
    val_loader = make_loader(args, "val", image_config)
    total_batches = len(train_loader)
    print(f"device={device} train_batches={total_batches} val_batches={len(val_loader)}", flush=True)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CTCLoss(blank=0)
    args.out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = batches = skipped = 0
        for step, (images, targets, sizes, widths) in enumerate(train_loader, 1):
            if step == 1 or step % 100 == 0:
                print(f"epoch={epoch}/{args.epochs} batch={step}/{total_batches} "
                      f"skipped_ctc={skipped}", flush=True)
            lengths = model.output_lengths(widths)
            adjacent_pairs = torch.arange(1, targets.size(1)) < sizes[:, None]
            repeats = ((targets[:, 1:] == targets[:, :-1]) & adjacent_pairs).sum(dim=1)
            valid = lengths >= sizes + repeats
            skipped += int((~valid).sum())
            if not valid.any():
                continue
            optimizer.zero_grad(set_to_none=True)
            log_probs = model(images[valid].to(device))
            loss = criterion(log_probs, targets[valid].to(device), lengths[valid], sizes[valid])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite CTC loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batches += 1
        if not batches:
            raise ValueError("No CTC-compatible samples: increase --max-width or --height")
        print(f"epoch={epoch}/{args.epochs} validating on {len(val_loader)} batches", flush=True)
        cer, wer = evaluate(model, val_loader, charset, device)
        print(f"epoch={epoch} loss={total_loss / batches:.4f} val_CER={cer:.4f} "
              f"val_WER={wer:.4f} skipped_ctc={skipped}", flush=True)
        checkpoint = {
            "architecture": args.architecture,
            "model_config": model.config,
            "image_config": image_config,
            "alphabet": charset.itos[1:],
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "val_cer": cer,
            "val_wer": wer,
        }
        save_checkpoint(args.out / "last.pt", checkpoint)
        if cer < best:
            best = cer
            save_checkpoint(args.out / "best.pt", checkpoint)


def run(architecture, model_type):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    score = commands.add_parser("evaluate")
    predict = commands.add_parser("predict")
    for command in (fit, score):
        command.add_argument("--labels", type=Path, default=Path("data/processed/kaggle/labels.csv"))
        command.add_argument("--charset", type=Path, default=Path("data/processed/kaggle/charset.json"))
        command.add_argument("--batch-size", type=int, default=8)
        command.add_argument("--limit", type=int, default=0, help="Random subset per split for smoke tests")
        command.add_argument("--seed", type=int, default=42)
    fit.add_argument("--epochs", type=int, default=10)
    fit.add_argument("--lr", type=float, default=0.0003)
    fit.add_argument("--height", type=int, choices=[32, 64] if architecture == "backbone" else [32],
                     default=64 if architecture == "backbone" else 32)
    fit.add_argument("--max-width", type=int, default=1024)
    fit.add_argument("--hidden-size", type=int, default=256)
    fit.add_argument("--out", type=Path, default=Path("artifacts") / f"{architecture}_ocr")
    fit.add_argument("--init-checkpoint", type=Path, help="Fine-tune an existing OCR checkpoint")
    if architecture == "backbone":
        from .backbone_ocr.backbone import RESNETS
        fit.add_argument("--backbone", choices=RESNETS, default="resnet18")
        fit.add_argument("--last-layer", choices=("layer2", "layer3", "layer4"), default="layer3")
        fit.add_argument("--no-pretrained", action="store_true")
        fit.add_argument("--freeze-backbone", action="store_true")
    for command in (predict, score):
        command.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("image", type=Path)
    predict.add_argument("--page", action="store_true", help="Split a straight page into lines")
    score.add_argument("--split", choices=("val", "test", "all"), default="test")
    score.add_argument("--predictions", type=Path, help="Save per-image predictions and edit counts")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.command == "train":
        if min(args.epochs, args.batch_size, args.hidden_size) < 1 or args.max_width < 4:
            parser.error("Expected positive epochs, batch size and hidden size, and max width >= 4")
        torch.manual_seed(args.seed)
        charset = Charset.load(args.charset)
        config = dict(num_classes=len(charset), hidden_size=args.hidden_size)
        if architecture == "backbone":
            config.update(backbone=args.backbone, last_layer=args.last_layer,
                          pretrained=not args.no_pretrained)
        image_config = dict(height=args.height, max_width=args.max_width, min_width=4)
        if args.init_checkpoint:
            if args.out.resolve() == args.init_checkpoint.resolve().parent:
                parser.error("Choose a different --out directory for fine-tuning")
            model, image_config = initialize_from_checkpoint(model_type, architecture,
                                                            args.init_checkpoint, charset)
        else:
            print(f"Preparing {architecture} OCR on {device} "
                  f"(pretrained={config.get('pretrained', False)})", flush=True)
            model = model_type(**config)
        if getattr(args, "freeze_backbone", False):
            model.freeze_backbone()
        args.architecture = architecture
        train(model, args, charset, image_config, device)
        return
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["architecture"] != architecture:
        parser.error(f"Checkpoint belongs to {checkpoint['architecture']} OCR")
    config = checkpoint["model_config"]
    if architecture == "backbone":
        config = dict(config, pretrained=False)
    model = model_type(**config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    charset = Charset(checkpoint["alphabet"])
    image_config = checkpoint["image_config"]
    if args.command == "evaluate":
        reference_charset = Charset.load(args.charset)
        loader = make_loader(args, args.split, image_config)
        if args.predictions:
            with args.predictions.open("w", encoding="utf-8-sig", newline="") as file:
                report = csv.writer(file)
                report.writerow(("path", "reference", "prediction", "char_edits", "word_edits"))
                cer, wer = evaluate(model, loader, charset, device, reference_charset, report)
        else:
            cer, wer = evaluate(model, loader, charset, device, reference_charset)
        print(f"{args.split} CER={cer:.4f} WER={wer:.4f}")
    else:
        with Image.open(args.image) as image:
            pixels = np.array(ImageOps.exif_transpose(image).convert("L"))
        lines = list(page_lines(pixels)) if args.page else [pixels]
        if not lines:
            parser.error("No text lines detected on the page")
        model.eval()
        with torch.inference_mode():
            for line in lines:
                tensor = image_tensor(line, **image_config)
                ids = model(tensor[None].to(device)).argmax(dim=-1).flatten().tolist()
                print(charset.decode_ctc(ids))
