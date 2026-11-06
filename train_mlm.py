"""Дообучение BERT (MLM) на корпусе одной группы.

Одинаковые база, seed, число эпох и объём данных нужны, чтобы модели
высокой и низкой группы были сопоставимы.

Короткий корпус больше не роняет обучение:
  * хвост короче блока не выбрасывается;
  * если блок один, он не уходит целиком в validation;
  * если блоков меньше двух, max_len уменьшается, пока текст не режется;
  * при одном блоке validation пропускается, а не падает с KeyError.

На малом корпусе высокий learning rate уводит perplexity вверх
(в пилоте 9.63 -> 11.27). Learning rate выбирается по числу токенов,
а в файл сохраняется эпоха с лучшим eval_loss, а не последняя.
"""
import argparse
import json
import math
import os
import random
import warnings

import torch
from torch.utils.data import Dataset
from transformers import (
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

try:
    from transformers import DataCollatorForWholeWordMask
except ImportError:  # transformers 5 убрал этот класс
    DataCollatorForWholeWordMask = None

from model_io import load_mlm, load_tokenizer


class ChunkDataset(Dataset):
    def __init__(self, blocks):
        self.blocks = blocks

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        return {"input_ids": self.blocks[i]}


class PadAwareCollator:
    """Дописывает attention_mask и не считает loss по PAD.

    DataCollatorForWholeWordMask отдаёт только input_ids и labels. Короткий
    хвост короче max_len, и без маски модель читает паддинг как текст.
    """

    def __init__(self, inner, tokenizer):
        self.inner = inner
        self.tokenizer = tokenizer

    def __call__(self, features):
        batch = self.inner(features)
        pad_id = self.tokenizer.pad_token_id
        ids = batch["input_ids"]
        if pad_id is None:
            batch["attention_mask"] = torch.ones_like(ids)
            return batch
        attn = ids.ne(pad_id).long()
        batch["attention_mask"] = attn
        if "labels" in batch:
            batch["labels"] = batch["labels"].masked_fill(attn.eq(0), -100)
            batch["input_ids"] = ids.masked_fill(attn.eq(0), pad_id)
        return batch


class BestWeights(TrainerCallback):
    """Держит в памяти веса с наименьшим eval_loss и останавливает обучение,
    если patience > 0 и loss не улучшается."""

    def __init__(self, model, patience):
        self.model = model
        self.patience = patience
        self.best = None
        self.bad = 0
        self.weights = None
        self.best_label = None
        self.started = False
        self.stopped = False

    def on_train_begin(self, args, state, control, **kwargs):
        self.started = True
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or "eval_loss" not in metrics:
            return control
        loss = float(metrics["eval_loss"])
        if self.best is None or loss < self.best - 1e-8:
            self.best = loss
            self.bad = 0
            self.best_label = None if not self.started else state.epoch
            self.weights = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        elif self.started and self.patience:
            self.bad += 1
            if self.bad >= self.patience:
                self.stopped = True
                control.should_training_stop = True
        return control

    def restore(self):
        if self.weights is not None:
            self.model.load_state_dict(self.weights)
            self.weights = None


def read_docs(path, max_docs, seed):
    with open(path, encoding="utf-8-sig") as f:
        docs = [line.strip() for line in f if line.strip()]
    if max_docs and len(docs) > max_docs:
        random.Random(seed).shuffle(docs)
        docs = docs[:max_docs]
    return docs


def build_blocks(docs, tokenizer, max_len):
    """Склеивает документы через [SEP] и режет на блоки. Хвост короче блока сохраняется."""
    body = max_len - 2
    if body < 1:
        raise ValueError("max_len должен быть не меньше 3")
    sep = tokenizer.sep_token_id
    cls_id = tokenizer.cls_token_id
    buf, blocks = [], []
    for i in range(0, len(docs), 1000):
        enc = tokenizer(docs[i:i + 1000], add_special_tokens=False, truncation=False)["input_ids"]
        for ids in enc:
            if not ids:
                continue
            buf.extend(ids + [sep])
            while len(buf) >= body:
                chunk, buf = buf[:body], buf[body:]
                blocks.append([cls_id] + chunk + [sep])
    if buf:
        blocks.append([cls_id] + buf + [sep])
    return blocks


def make_blocks(docs, tokenizer, max_len, min_len=16):
    """Возвращает (блоки, фактически использованный max_len).

    Если при запрошенной длине получается меньше двух блоков, длина
    уменьшается. Один короткий документ всё равно даёт один блок:
    validation тогда не берётся, и обучающая выборка не пустеет.
    """
    chosen = max_len
    blocks = build_blocks(docs, tokenizer, chosen)
    while len(blocks) < 2 and chosen > min_len:
        nxt = max(min_len, chosen // 2)
        if nxt == chosen:
            break
        chosen = nxt
        blocks = build_blocks(docs, tokenizer, chosen)
    return blocks, chosen


def val_count(n_blocks, val_ratio):
    """Сколько блоков отдать в validation, оставив хотя бы один на обучение."""
    if n_blocks < 2:
        return 0
    n_val = max(1, int(n_blocks * val_ratio))
    return min(n_val, n_blocks - 1)


def choose_lr(n_tokens, user_lr):
    if user_lr is not None:
        return user_lr
    # 5e-5 на паре тысяч токенов сдвигает модель хуже базы.
    return 2e-5 if n_tokens < 100_000 else 5e-5


def freeze_bottom(model, n_layers):
    if n_layers <= 0:
        return 0
    bert = getattr(model, "bert", None) or model.base_model
    for p in bert.embeddings.parameters():
        p.requires_grad = False
    layers = list(bert.encoder.layer)
    n = min(n_layers, len(layers))
    for layer in layers[:n]:
        for p in layer.parameters():
            p.requires_grad = False
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--max_docs", type=int, default=0, help="0 = весь файл")
    ap.add_argument("--val_ratio", type=float, default=0.02)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=None, help="по умолчанию 2e-5 на малом корпусе и 5e-5 на большом")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--mlm_prob", type=float, default=0.15)
    ap.add_argument("--wwm", action="store_true", help="маскировать слово целиком")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=0, help="0 = не останавливать раньше, но сохранить лучшую эпоху")
    ap.add_argument("--freeze_bottom", type=int, default=0, help="сколько нижних слоёв BERT заморозить")
    args = ap.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(os.cpu_count() or 1)
    set_seed(args.seed)
    tokenizer = load_tokenizer(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.sep_token
    model = load_mlm(args.base_model)
    frozen = freeze_bottom(model, args.freeze_bottom)

    docs = read_docs(args.train_file, args.max_docs, args.seed)
    if not docs:
        raise SystemExit(f"в {args.train_file} нет документов")
    blocks, used_len = make_blocks(docs, tokenizer, args.max_len)
    if not blocks:
        raise SystemExit("после токенизации не осталось ни одного блока")
    if used_len != args.max_len:
        print(f"max_len {args.max_len} -> {used_len}: иначе обучающих блоков меньше двух")
    random.Random(args.seed).shuffle(blocks)
    n_val = val_count(len(blocks), args.val_ratio)
    val_blocks, train_blocks = blocks[:n_val], blocks[n_val:]
    n_tokens = sum(len(b) for b in train_blocks)
    lr = choose_lr(n_tokens, args.lr)
    print(f"docs={len(docs)} blocks={len(blocks)} train={len(train_blocks)} val={len(val_blocks)} "
          f"max_len={used_len} tokens={n_tokens} lr={lr:g} frozen_layers={frozen}")
    if len(val_blocks) == 0:
        print("validation пропущена: блок один, eval_loss считать не на чем")

    if args.wwm and DataCollatorForWholeWordMask is None:
        raise SystemExit("эта версия transformers не содержит DataCollatorForWholeWordMask; для Arc используйте train_lora.py")
    collator_cls = DataCollatorForWholeWordMask if args.wwm else DataCollatorForLanguageModeling
    # Новый whole_word_mask=True требует offset_mapping. После склейки в блоки
    # границ символов уже нет, границы слова — префикс ##. Старый collator это умеет.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="DataCollatorForWholeWordMask is deprecated")
        inner = collator_cls(tokenizer=tokenizer, mlm=True, mlm_probability=args.mlm_prob, seed=args.seed)
    collator = PadAwareCollator(inner, tokenizer)
    use_eval = len(val_blocks) > 0
    steps = max(1, math.ceil(len(train_blocks) / max(1, args.batch_size)))
    targs = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=0.06,
        weight_decay=0.01,
        eval_strategy="epoch" if use_eval else "no",
        save_strategy="no",
        logging_steps=max(1, min(100, steps)),
        fp16=args.fp16 and torch.cuda.is_available(),
        dataloader_pin_memory=torch.cuda.is_available(),
        seed=args.seed,
        report_to="none",
    )
    keeper = BestWeights(model, args.patience)
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ChunkDataset(train_blocks),
        eval_dataset=ChunkDataset(val_blocks) if use_eval else None,
        data_collator=collator,
        callbacks=[keeper],
    )

    before = after = None
    best_label = None
    if use_eval:
        before = trainer.evaluate()["eval_loss"]
    trainer.train()
    keeper.restore()
    best_label = keeper.best_label
    if use_eval:
        after = trainer.evaluate()["eval_loss"]
        where = "веса до обучения" if best_label is None else f"эпоха {best_label:g}"
        print(f"val perplexity: {math.exp(before):.2f} -> {math.exp(after):.2f} (лучшая точка: {where})")
        if best_label is None:
            print("дообучение не улучшило отложенный блок, в файл записаны исходные веса")
    else:
        print("perplexity не посчитана: нет отложенного блока")

    os.makedirs(args.output_dir, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    report = {
        "docs": len(docs),
        "blocks": len(blocks),
        "train_blocks": len(train_blocks),
        "val_blocks": len(val_blocks),
        "max_len": used_len,
        "train_tokens": n_tokens,
        "lr": lr,
        "epochs": args.epochs,
        "patience": args.patience,
        "frozen_layers": frozen,
        "wwm": bool(args.wwm),
        "seed": args.seed,
        "val_loss_before": before,
        "val_loss_after": after,
        "best_epoch": best_label,
        "early_stopped": keeper.stopped,
    }
    with open(os.path.join(args.output_dir, "train_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
