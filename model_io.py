"""Загрузка RuBERT с теми же флагами в обучении и в подсчёте вероятностей."""
from transformers import AutoModelForMaskedLM, AutoTokenizer


def load_tokenizer(name_or_path, **kwargs):
    kwargs.setdefault("use_fast", True)
    # В transformers 4.57 пустой tokenizer_config без transformers_version
    # ошибочно считается Mistral-токенизатором. Для RuBERT исходное правило
    # токенизации менять нельзя: иначе обучение и подсчёт разойдутся.
    kwargs.setdefault("fix_mistral_regex", False)
    return AutoTokenizer.from_pretrained(name_or_path, **kwargs)


def load_mlm(name_or_path):
    return AutoModelForMaskedLM.from_pretrained(name_or_path)
