"""Стемминг для игнор-листа и склейка фраз только по служебным словам.

Игнор-лист методики буквальный: «инженер» снимал пометку, а «инженером» и
«инженерной» оставались. Здесь сравниваются основы, а не точная строка.
"""
import re

# Слова методики (п. 4.3), которые нельзя выделять автоматически.
DEFAULT_IGNORE = ("инженер", "математика", "техника", "ответственность", "развитие")

# Закрытый класс. Местоимения сюда не входят: для личности они содержательны
# (частотность «я», «мы»), а не просто клей между словами.
FUNCTION_WORDS = {
    "и", "а", "но", "или", "да", "ни", "либо", "то", "что", "чтобы", "как", "когда",
    "если", "хотя", "пока", "будто", "чем", "тем", "не", "же", "ли", "бы", "б",
    "вот", "вон", "ну", "ка", "таки", "в", "во", "на", "с", "со", "по", "к", "ко",
    "о", "об", "обо", "за", "от", "ото", "до", "из", "изо", "у", "для", "при",
    "без", "безо", "над", "надо", "под", "подо", "про", "через", "сквозь", "между",
    "пред", "перед", "предо", "ради", "близ", "среди", "из-за", "из-под",
    "это", "этот", "эта", "эти", "этим", "этом", "того", "тем", "тоже", "также",
    "ведь", "лишь", "только", "уже", "еще", "ещё", "даже", "разве", "неужели",
}

# Сначала длинные окончания, иначе «ость» не дойдёт до сравнения.
_ENDINGS = (
    "остями", "остью", "остях", "остей", "остям",
    "ениями", "ениях", "ением", "ении",
    "аниями", "аниях", "анием", "ании",
    "иями", "ями", "ами",
    "ого", "его", "ому", "ему", "ыми", "ими",
    "ости", "ость",
    "ение", "ание",
    "ного", "ному", "ными", "ных", "ным", "ною", "ное", "ной", "ная", "ные", "ном",
    "ами", "ях", "ах", "ов", "ев", "ом", "ем", "ам", "ям",
    "ая", "яя", "ое", "ее", "ые", "ие", "ый", "ий", "ой", "ей", "ую", "юю",
    "ия", "ий", "ие", "ию", "ии",
    "ешь", "ете", "ут", "ют", "ат", "ят", "ла", "ло", "ли", "ть", "ти",
    "а", "я", "ы", "и", "е", "у", "ю", "о", "й",
)
_EXTRA = {"н", "нн"}


def norm_word(word):
    w = str(word).lower().replace("ё", "е")
    w = re.sub(r"[^a-zа-я\-]", "", w)
    return w.strip("-")


def stem_ru(word):
    """Грубая основа: две попытки снять флективное окончание, основа не короче 3."""
    w = norm_word(word)
    if len(w) <= 3:
        return w
    for _ in range(2):
        cut = False
        for end in _ENDINGS:
            stem = w[: -len(end)]
            if w.endswith(end) and len(stem) >= 3:
                w = stem
                cut = True
                break
        if not cut:
            break
    return w


def same_stem(a, b):
    sa, sb = stem_ru(a), stem_ru(b)
    if not sa or not sb:
        return False
    if sa == sb:
        return True
    short, long = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
    if len(short) >= 5 and long.startswith(short) and long[len(short):] in _EXTRA:
        return True
    return False


class IgnoreList:
    def __init__(self, words=DEFAULT_IGNORE):
        self.exact = set()
        self.stems = set()
        for w in words:
            n = norm_word(w)
            if not n:
                continue
            self.exact.add(n)
            self.stems.add(stem_ru(n))

    def __contains__(self, word):
        n = norm_word(word)
        if not n:
            return False
        if n in self.exact:
            return True
        st = stem_ru(n)
        if st in self.stems:
            return True
        for base in self.stems:
            if len(base) >= 5 and st.startswith(base) and st[len(base):] in _EXTRA:
                return True
            if len(st) >= 5 and base.startswith(st) and base[len(st):] in _EXTRA:
                return True
        return False

    def __iter__(self):
        return iter(self.exact)

    def __len__(self):
        return len(self.exact)


_FUNCTION_NORM = {norm_word(w) for w in FUNCTION_WORDS}


def is_function_word(word):
    return norm_word(word) in _FUNCTION_NORM
