# bs-learner

Два режима. Доменный: `train_mlm.py` дообучает RuBERT, `scoring.py` размечает слова и фразы. Личностный: те же модели сравниваются между высоким и низким полюсом черты Большой пятёрки.

База везде одна: `DeepPavlov/rubert-base-cased`. Для сопоставимости у пары моделей общие seed, токенизатор, число эпох и длина блока.

## Доменные корпуса

1. Текстовый файл, один документ на строку. Объём и число эпох одинаковые для всех доменов.
2. Дообучение:

       python train_mlm.py --base_model DeepPavlov/rubert-base-cased --train_file data/reddit.txt --output_dir models/reddit --max_docs 200000 --wwm
       python train_mlm.py --base_model DeepPavlov/rubert-base-cased --train_file data/official.txt --output_dir models/official --max_docs 200000 --wwm

3. Предразметка. Синий цвет модуль не ставит: для действий нужна морфология, а не MLM.

       python scoring.py --base DeepPavlov/rubert-base-cased \
           --domain colloquial=models/colloquial --domain official=models/official \
           --color colloquial=yellow --color official=violet \
           --input essays.jsonl --calibrate essays_same_task.txt \
           --out result.jsonl --cards_out cards.csv --vocab_out domain_vocab.csv

   `essays.jsonl`: строки `{"id": "...", "text": "..."}`. `.txt` — одно эссе на строку.

4. Сравнение с разметкой:

       python evaluate.py --pred result.jsonl --gold expert1.jsonl --color yellow
       python evaluate.py --pred result.jsonl --gold expert1.jsonl --gold2 expert2.jsonl --color yellow
       python evaluate.py --gold expert1.jsonl --gold2 expert2.jsonl --color yellow

   Последняя команда считает согласие спанов, когда границ слов ещё нет. `expert*.jsonl`: `{"id": "...", "spans": [{"start": 0, "end": 12, "color": "yellow"}]}`.

`lp` в результате — средний log P подтокена, не сумма. Длинное слово больше не получает z только из-за числа кусков. z робастный: медиана и MAD, а если MAD равна нулю — средняя абсолютная ошибка. Иначе на ряде `0, 0, 0, 10` обычное СКО прячет выброс ниже порога 2.

## Большая пятёрка

RusPersonality в репозиторий не входит. Корпус присылают по запросу на centr_rus_yaz@mail.ru (база RusIdiolect). В выгрузке нужны текст, автор и числовой балл. Подходят имена `extraversion` / `экстраверсия` и так же для доброжелательности, сознательности, нейротизма, открытости. Если есть `emotional_stability`, нейротизм берётся с обратным знаком. Колонки тёмной триады (`machiavellianism`, `narcissism`, `psychopathy`) обрабатываются тем же кодом, когда они есть; открытого корпуса эссе с этими шкалами нет.

Пример строки:

    {"author_id": "a1", "text": "...", "genre": "letter", "native": true, "deceptive": false, "extraversion": 4.8, "agreeableness": 3.1, "conscientiousness": 4.2, "neuroticism": 2.0, "openness": 3.9}

Запуск одной черты:

    python run_traits.py --input data/ruspersonality.jsonl --traits extraversion

Скрипт сам делает четыре шага.

1. `prepare_traits.py` убирает обман, неродной язык, клинический подкорпус, ссылки, дубли и тексты короче 30 слов. Жанр, который есть только у одного полюса, выкидывается. Авторы делятся на внешние квантили (сначала 25%, порог расширяется, если в группе мало людей). Один автор целиком попадает в train, discover или confirm. Объём слов в двух train-файлах выравнивается.
2. Две модели MLM с `--wwm`, одним seed и одним `max_len`. На малом корпусе learning rate 2e-5, на большом 5e-5. Если нижних токенов меньше 8000, заморожены эмбеддинги и 8 нижних слоёв. В каталог пишется эпоха с лучшим eval loss, а не последняя: на коротких эссе perplexity иначе уходит вверх. Хвост короче блока не выбрасывается. Один блок не отдаётся целиком в validation и не роняет обучение с `KeyError`.
3. `markers.py` считает на discover средний log P слова у High и у Low. Строгий маркер высокого полюса: `z_high >= 2` и `z_low <= -2`. Рейтинг по `z` разности нужен, когда строгих слов мало.
4. `validate_markers.py` на confirm считает по авторам точный тест Фишера и сравнивает простой счётчик маркеров с базой «всегда больший класс».

Файлы: `data/traits/<черта>/train_high.txt`, `train_low.txt`, `discover.jsonl`, `confirm.jsonl`, `markers.csv`, `validation.json`. Модели: `models/mlm_<черта>_high` и `_low`.

Повторный запуск не переучивает модель, если рядом лежит `train_report.json`. Заново: `--retrain` и `--reprepare`.

На CPU батч обучения 4 при накоплении градиента 4 (эффективно 16). Схема маскирования при поиске маркеров по умолчанию `l2r`: для первого подтокена скрыто всё слово, для последнего только он. `--scheme stride` маскирует каждое четвёртое слово окна одним проходом и на длинном корпусе заметно быстрее; контекст при этом чуть беднее, обе модели должны идти с одной схемой.

Маркер — это сдвиг вероятности между двумя моделями. Он не измеряет черту человека и не заменяет экспертную карточку методики.

## Выход разметки эссе

- `result.jsonl`: слова с `lp`, `lp_sum`, `n_sub`, `odd`, `D`, `z`, `flag`, `pred_colors`; `phrases`; `cards`.
- `cards.csv` (разделитель `;`, UTF-8 с BOM): машинные поля карточки. Поля эксперта пустые. Пересекающиеся кандидаты склеиваются в одну цитату; основной цвет у сигнала, который сильнее превысил свой порог, остальное уходит в доп. коды.
- `domain_vocab.csv`: формы, прошедшие игнор-лист, по среднему z.

## Разметка v2

Правила по цветам методики поверх синтаксиса `natasha`; MLM нужна только для подсказки исправления опечаток. Что изменилось и как это сравнивается со старым прогоном — в `Разметка_v2.md`.

    python markup_v2.py --out_dir data/markup_v2
    python compare_markup.py --run "v2=data/markup_v2/result.jsonl"
    python essays_to_docx.py --cards data/markup_v2/cards.csv --out data/markup_v2/essays_marked.docx

`--no_mlm` убирает подсказку опечаток. `--images` включает жёлтые «образы» по log P (`--image_model domain` — LoRA по фолдам из `train_domain_oof.py`, `base` — RuBERT); на эталоне они снижали точность жёлтого. Значения log P кэшируются в `data/markup_v2_lp_cache.json`.

## Параметры

- `--z_thr` (2.0) — порог на робастный z. `--z_stat mean` возвращает среднее и обычное СКО.
- `--odd_percentile` (99) — красный цвет ставится верхнему хвосту oddballness на калибровочных текстах. `--odd_thr` задаёт порог явно; старое значение 0.9 для этого корпуса слишком широкое.
- `--ignore_file` — дополнительные слова. Сравнение по основе: «инженером» и «инженерной» снимаются вместе с «инженер».
- `--calibrate` — тексты того же задания для среднего и масштаба. Без файла масштаб считается по входу, но по всей пачке сразу, не по одному короткому эссе.
- `--max_gap` — сколько служебных слов можно пропустить внутри фразы. Пропускаются союзы, предлоги и частицы, не любое слово. Запятая фразу рвёт.
- `--scheme l2r|word|stride` — как маскировать слово при подсчёте вероятности.
- `--patience` — ранняя остановка. Даже при 0 в файл попадает лучшая эпоха, а не последняя.
- `--freeze_bottom` — сколько нижних слоёв не обучать.
- Сопоставимость по теме: если корпуса различаются жанром, и D, и маркер черты частично измеряют тему.
