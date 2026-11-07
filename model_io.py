"""Загрузка RuBERT с теми же флагами в обучении и в подсчёте вероятностей."""
import json
import os

from transformers import AutoModelForMaskedLM, AutoTokenizer


def load_tokenizer(name_or_path, **kwargs):
    kwargs.setdefault("use_fast", True)
    # В transformers 4.57 пустой tokenizer_config без transformers_version
    # ошибочно считается Mistral-токенизатором. Для RuBERT исходное правило
    # токенизации менять нельзя: иначе обучение и подсчёт разойдутся.
    kwargs.setdefault("fix_mistral_regex", False)
    return AutoTokenizer.from_pretrained(name_or_path, **kwargs)


def load_mlm(name_or_path):
    """Полная модель или каталог LoRA-адаптера; адаптер вливается в веса базы."""
    adapter = os.path.join(str(name_or_path), "adapter_config.json")
    if os.path.exists(adapter):
        from peft import PeftModel
        with open(adapter, encoding="utf-8") as f:
            base = json.load(f)["base_model_name_or_path"]
        model = PeftModel.from_pretrained(AutoModelForMaskedLM.from_pretrained(base), str(name_or_path))
        return model.merge_and_unload()
    return AutoModelForMaskedLM.from_pretrained(name_or_path)
