"""LoRA-дообучение RuBERT (MLM) на одном полюсе.

Intel Arc считается через официальный PyTorch XPU: устройство `xpu`, fp32,
без GradScaler и без autocast. IPEX не используется: после PyTorch 2.8 его
сменил встроенный XPU.

QLoRA (bitsandbytes, 4 бита) на Arc A/B заявлена, но Arc 140T — встроенная
Lunar Lake, не дискретная A/B. Для RuBERT-base 4 бита не нужны: модель
помещается в память, а шум квантизации попал бы в log P маркеров.

bf16 на этой Arc даёт MLM-loss около 14 при 3.5 на CPU. Обучение идёт в fp32
и с immediate command lists: без них очередь Level Zero рвётся через
несколько десятков шагов.
"""
import argparse
import json
import math
import os
import random
import shutil

# На Arc 140T обычная очередь Level Zero через несколько десятков шагов
# падает с OUT_OF_RESOURCES. Immediate command lists это снимают.
# Включать их нужно до импорта torch. В bf16 они портят loss, поэтому fp32.
os.environ["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "1"
os.environ["SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS"] = "1"

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader
from transformers import set_seed

from model_io import load_mlm, load_tokenizer
from train_mlm import ChunkDataset, make_blocks, read_docs


class WholeWordCollator:
    """Маскирует слово целиком по префиксу ##.

    В transformers 5 DataCollatorForWholeWordMask удалён, а новый
    whole_word_mask требует offset_mapping. После склейки в блоки границ
    символов уже нет, границы слова остаются в префиксе ##.
    """

    def __init__(self, tokenizer, mlm_probability=0.15, seed=42, pad_to=None):
        self.tokenizer = tokenizer
        # На Arc новая ширина батча — новое ядро, и на нём Level Zero падает
        # с OUT_OF_RESOURCES. Одна ширина на всё обучение.
        self.pad_to = pad_to
        self.mlm_probability = mlm_probability
        self.rng = random.Random(seed)
        self.mask_id = tokenizer.mask_token_id
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.special = set(tokenizer.all_special_ids)
        self.vocab = len(tokenizer)

    def __call__(self, features):
        sequences = [feature["input_ids"] for feature in features]
        width = max([len(seq) for seq in sequences] + [self.pad_to or 0])
        input_ids = torch.full((len(sequences), width), self.pad_id, dtype=torch.long)
        labels = torch.full((len(sequences), width), -100, dtype=torch.long)
        for row, seq in enumerate(sequences):
            tokens = self.tokenizer.convert_ids_to_tokens(seq)
            words = []
            for index, token in enumerate(tokens):
                if seq[index] in self.special:
                    continue
                if token.startswith("##") and words:
                    words[-1].append(index)
                else:
                    words.append([index])
            order = list(words)
            self.rng.shuffle(order)
            budget = max(1, int(round(len(seq) * self.mlm_probability)))
            covered = 0
            chosen = []
            for word in order:
                if covered >= budget and chosen:
                    break
                chosen.append(word)
                covered += len(word)
            for index, token_id in enumerate(seq):
                input_ids[row, index] = token_id
            for word in chosen:
                for index in word:
                    labels[row, index] = seq[index]
                    roll = self.rng.random()
                    if roll < 0.8:
                        input_ids[row, index] = self.mask_id
                    elif roll < 0.9:
                        input_ids[row, index] = self.rng.randrange(self.vocab)
        attention = input_ids.ne(self.pad_id).long()
        return {"input_ids": input_ids, "attention_mask": attention, "labels": labels}


def fill_tail(blocks, width, donors):
    """Короткий последний блок добивается токенами из начала корпуса.

    На Arc 140T нули в attention_mask роняют Level Zero (OUT_OF_RESOURCES) даже
    на forward без градиента. Паддинга в батче быть не должно.
    """
    out = list(blocks)
    pool = [t for b in donors for t in b[1:-1]]
    for i, b in enumerate(out):
        need = width - len(b)
        if need > 0 and pool:
            filler = (pool * (need // max(1, len(pool)) + 1))[:need]
            out[i] = b[:-1] + filler + [b[-1]]
    return out


def xpu_device():
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        raise SystemExit(
            "Intel XPU недоступен. Нужен Python 3.12 и "
            "pip install torch --index-url https://download.pytorch.org/whl/xpu"
        )
    torch.xpu.set_device(0)
    return torch.device("xpu")


def trainable_state(model):
    return {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}


def restore_trainable(model, state):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, tensor in state.items():
            params[name].copy_(tensor.to(params[name].device))


def move_batch(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def _gpu_glitch(exc):
    text = str(exc)
    return "OUT_OF_RESOURCES" in text or "DEVICE_LOST" in text or "OUT_OF_DEVICE_MEMORY" in text


class XpuGlitch(Exception):
    """Валидация оборвалась после живых батчей. Устройство в этом процессе уже мёртвое."""

    def __init__(self, partial, seen):
        self.partial = partial
        self.seen = seen


def run_epoch(model, loader, device, optimizer, accum, train, skip_steps=0, on_step=None, on_glitch=None):
    model.train(train)
    total, seen = 0.0, 0
    if train:
        optimizer.zero_grad(set_to_none=True)
    step = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            if train:
                step += 1
                if step <= skip_steps:
                    continue
            try:
                batch = move_batch(batch, device)
                loss = model(**batch).loss
                if train:
                    (loss / accum).backward()
                    if step % accum == 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], 1.0
                        )
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    torch.xpu.synchronize()
            except RuntimeError as exc:
                if not _gpu_glitch(exc):
                    raise
                where = f"шаге {step}" if train else "валидации"
                print(f"обрыв XPU на {where}: {exc}", flush=True)
                if train:
                    if on_glitch:
                        try:
                            # Шаг, на котором очередь Level Zero рвётся, при повторе
                            # падает снова. Пропускаем его и продолжаем со следующего.
                            on_glitch(step)
                        except Exception as save_exc:
                            print(f"не сохранилось: {save_exc}", flush=True)
                    raise SystemExit(2)
                # После ошибки очередь Level Zero в этом процессе мертва, но
                # уже посчитанные батчи валидации ещё можно сохранить.
                partial = total / seen if seen else float("nan")
                raise XpuGlitch(partial, seen) from exc
            if train and (step == 1 or step % 20 == 0):
                print(f"  шаг {step} loss {float(loss.detach()):.4f}", flush=True)
            if train and on_step and step % 10 == 0:
                on_step(step)
            tokens = int(batch["labels"].ne(-100).sum().item())
            total += float(loss.detach()) * max(tokens, 1)
            seen += max(tokens, 1)
    if train and step % accum and step > skip_steps:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    mean = total / seen if seen else float("nan")
    return mean


def attach_lora(model, rank, alpha, dropout):
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=["query", "key", "value"],
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def train(args):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    device = xpu_device()
    name = torch.xpu.get_device_name(0)
    print(f"device={name} dtype=fp32", flush=True)
    set_seed(args.seed)
    tokenizer = load_tokenizer(args.base_model)
    docs = read_docs(args.train_file, 0, args.seed)
    if not docs:
        raise SystemExit(f"пустой файл {args.train_file}")
    blocks, used_len = make_blocks(docs, tokenizer, args.max_len)
    val_docs = read_docs(args.valid_file, 0, args.seed) if args.valid_file else []
    val_blocks = make_blocks(val_docs, tokenizer, used_len)[0] if val_docs else []
    if len(val_blocks) < 1:
        val_blocks = []
    val_blocks = fill_tail(val_blocks, used_len, val_blocks + blocks)
    blocks = fill_tail(blocks, used_len, blocks)
    print(
        f"docs={len(docs)} blocks={len(blocks)} val_blocks={len(val_blocks)} "
        f"max_len={used_len}",
        flush=True,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.output_dir / "progress.json"
    best_dir = args.output_dir / "best"

    def load_meta():
        if progress_path.exists():
            return json.loads(progress_path.read_text(encoding="utf-8"))
        return {}

    def store_meta(updates):
        meta = load_meta()
        meta.update(updates)
        progress_path.write_text(json.dumps(meta), encoding="utf-8")

    meta = load_meta()
    done = 0
    base = load_mlm(args.base_model)
    if progress_path.exists() and (args.output_dir / "adapter_config.json").exists():
        done = meta.get("done_steps", 0)
        model = PeftModel.from_pretrained(base, args.output_dir, is_trainable=True)
        print(f"продолжение с шага {done}", flush=True)
    else:
        model = attach_lora(base, args.rank, args.alpha, args.dropout)
    model.to(device)

    def save_step(step, skipped=False):
        # Сначала номер шага: если сохранение весов уронит процесс,
        # следующий запуск всё равно перескочит сломанный батч.
        updates = {"done_steps": step}
        if skipped:
            skipped_steps = load_meta().get("skipped_steps", [])
            if step not in skipped_steps:
                skipped_steps.append(step)
            updates["skipped_steps"] = skipped_steps
        store_meta(updates)
        print(f"сохранён шаг {step}", flush=True)
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)

    def remember_best(epoch, current):
        # Копируем файлы, а не тензоры: к этому моменту save_step уже записал
        # адаптер, а после обрыва валидации читать тензоры с Arc нельзя.
        temporary = args.output_dir / "best_tmp"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True, exist_ok=True)
        for filename in (
            "adapter_config.json",
            "adapter_model.safetensors",
            "tokenizer_config.json",
            "tokenizer.json",
            "special_tokens_map.json",
        ):
            source = args.output_dir / filename
            if source.exists():
                shutil.copyfile(source, temporary / filename)
        if best_dir.exists():
            shutil.rmtree(best_dir)
        temporary.rename(best_dir)
        store_meta({"best_val": current, "best_epoch": epoch})
        print(f"лучший адаптер: эпоха {epoch} val {current:.4f}", flush=True)

    collator = WholeWordCollator(tokenizer, seed=args.seed, pad_to=used_len)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        ChunkDataset(blocks), batch_size=args.batch_size, shuffle=True,
        collate_fn=collator, generator=generator,
    )
    # Маски валидации фиксируются один раз: на малом корпусе случайная маска
    # двигает val loss той же модели от 1.56 до 2.19, и ранняя остановка
    # реагировала бы на маску, а не на обучение.
    val_collator = WholeWordCollator(tokenizer, seed=args.seed + 1000, pad_to=used_len)
    val_loader = [
        val_collator([{"input_ids": b} for b in val_blocks[i:i + args.batch_size]])
        for _ in range(args.val_repeats)
        for i in range(0, len(val_blocks), args.batch_size)
    ] if val_blocks else None

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )
    init_dir = args.output_dir / "init"
    if done == 0 and not (init_dir / "adapter_model.safetensors").exists():
        model.save_pretrained(init_dir)
        tokenizer.save_pretrained(init_dir)

    device_dead = False

    def measured_val():
        nonlocal device_dead
        try:
            return run_epoch(model, val_loader, device, optimizer, args.grad_accum, train=False)
        except XpuGlitch as exc:
            device_dead = True
            if exc.seen <= 0:
                raise SystemExit(2)
            print(
                f"валидация оборвана, в среднем {exc.seen} токенов, loss {exc.partial:.4f}",
                flush=True,
            )
            return exc.partial

    before = meta.get("val_loss_before")
    if val_loader is not None and before is None:
        before = measured_val()
        store_meta({"val_loss_before": before})
        print(f"val loss до обучения {before:.4f}  perplexity {math.exp(before):.2f}", flush=True)
        if device_dead:
            raise SystemExit(2)

    best_loss = meta.get("best_val", before)
    best_epoch = meta.get("best_epoch", 0) if done else 0
    stopped = False
    bad = 0
    skip = done
    offset = 0
    steps_per_epoch = len(train_loader)
    for epoch in range(1, args.epochs + 1):
        this_skip = min(skip, steps_per_epoch)
        skip -= this_skip
        if this_skip >= steps_per_epoch:
            offset += steps_per_epoch
            continue
        train_loss = run_epoch(
            model, train_loader, device, optimizer, args.grad_accum, train=True,
            skip_steps=this_skip,
            on_step=lambda step, base=offset: save_step(base + step),
            on_glitch=lambda step, base=offset: save_step(base + step, skipped=True),
        )
        save_step(offset + steps_per_epoch)
        message = f"эпоха {epoch} train_loss {train_loss:.4f}"
        current = train_loss
        if val_loader is not None:
            current = measured_val()
            message += f" val_loss {current:.4f} perplexity {math.exp(current):.2f}"
        print(message, flush=True)
        if best_loss is None or current < best_loss - 1e-8:
            best_loss = current
            best_epoch = epoch
            remember_best(epoch, current)
            bad = 0
        else:
            bad += 1
            if args.patience and bad >= args.patience:
                stopped = True
                print("ранняя остановка, оставляю лучший адаптер", flush=True)
        offset += steps_per_epoch
        if stopped or epoch == args.epochs:
            break
        if device_dead:
            raise SystemExit(2)
    if best_epoch == 0 and (init_dir / "adapter_model.safetensors").exists():
        for name_in_init in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copyfile(init_dir / name_in_init, args.output_dir / name_in_init)
        print("эпохи не улучшили val, оставлен стартовый адаптер", flush=True)
    elif (best_dir / "adapter_model.safetensors").exists():
        for name_in_best in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copyfile(best_dir / name_in_best, args.output_dir / name_in_best)
        print("в каталог адаптера записан лучший чекпоинт", flush=True)
    else:
        model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    after = best_loss if best_epoch else before
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    report = {
        "method": "lora",
        "qlora": False,
        "qlora_reason": "Arc 140T держит RuBERT целиком; 4-битный шум смешал бы маркеры log P",
        "device": name,
        "dtype": "fp32",
        "base_model": args.base_model,
        "rank": args.rank,
        "alpha": args.alpha,
        "dropout": args.dropout,
        "target_modules": ["query", "key", "value"],
        "lr": args.lr,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "max_len": used_len,
        "seed": args.seed,
        "docs": len(docs),
        "blocks": len(blocks),
        "val_blocks": len(val_blocks),
        "val_repeats": args.val_repeats,
        "trainable_params": trainable,
        "best_epoch": best_epoch,
        "early_stopped": stopped,
        "val_loss_before": before,
        "val_loss_after": after,
        "skipped_steps": load_meta().get("skipped_steps", []),
    }
    (args.output_dir / "train_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if before is not None and after is not None:
        print(
            f"val perplexity: {math.exp(before):.2f} -> {math.exp(after):.2f} "
            f"(лучшая эпоха {best_epoch})",
            flush=True,
        )
    print(f"адаптер -> {args.output_dir}", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="DeepPavlov/rubert-base-cased")
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--valid_file")
    ap.add_argument("--output_dir", required=True, type=lambda value: __import__("pathlib").Path(value))
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_repeats", type=int, default=1,
                    help="сколько разных фиксированных масок на каждый блок валидации")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
