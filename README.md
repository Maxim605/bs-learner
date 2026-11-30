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

## Эксперимент: лексические маркеры по демографическим группам (author_profiling)

Пайплайн сравнивает три независимо дообученные LoRA-модели на одном и том же
задаче восстановления маскированных токенов: `female`, `male` и `control`
(сбалансированная смесь). Маркер — слово, которое специализированная модель
ожидает сильнее, чем контрольная, с статистикой на уровне авторов.

  python run_author_experiments.py --help   # полный список команд и флагов

### Этапы

  # 1. Подготовка корпусов (natural-only, авторы везде, балансировка, крайние
  #    возрастные группы по квантилям)
  python run_author_experiments.py prepare --scenario gender --seed 42

  # 2. Дообучить LoRA три модели (A, B, control) на выровненных корпусах.
  #    Обучение на Arc 140T в fp32, batch 1, grad_accum 8, max_len 96.
  python run_author_experiments.py train --scenario gender --batch_size 1 \
      --grad_accum 8 --max_len 96 --epochs 2 --patience 1

  # 3. Подсчёт PLL-word-l2r для трёх моделей над отложенными текстами.
  #    --limit 60 — пилот: по 60 текстов на полюс; уберите для полного прогона.
  python run_author_experiments.py score --scenario gender --split valid \
      --models models/lora/gender.json --out data/author_profiling/gender_valid_scored.jsonl \
      --batch_size 16 --max_len 96 --device xpu --limit 60
  python run_author_experiments.py score --scenario gender --split test \
      --models models/lora/gender.json --out data/author_profiling/gender_test_scored.jsonl \
      --batch_size 16 --max_len 96 --device xpu --limit 60

  # 4. Порог |D| калибруется внутри этапа 5 из валидационного файла
  #    (author_markers.py -> calibrate_d_threshold).

  # 5. Маркеры на тесте: D = G_female - G_male, перестановки по авторам, BH.
  python run_author_experiments.py markers --scenario gender \
      --input data/author_profiling/gender_test_scored.jsonl \
      --validation data/author_profiling/gender_valid_scored.jsonl \
      --pole_a female --pole_b male --out data/author_profiling/gender_markers.csv \
      --background data/author_profiling/gender_background.json \
      --alpha 0.05 --n_perm 300 --min_authors 2

  # 6. Обогащение категориями Newman/Pennebaker (важно: --side обязателен).
  python evaluate_theory.py --markers data/author_profiling/gender_markers.csv \
      --background data/author_profiling/gender_background.json \
      --trait gender --side female --out data/author_profiling/theory_gender_female.json
  python evaluate_theory.py --markers data/author_profiling/gender_markers.csv \
      --background data/author_profiling/gender_background.json \
      --trait gender --side male --out data/author_profiling/theory_gender_male.json

  # 7. Парная проверка: один автор, естественный текст и имитация чужого пола.
  #    Входной jsonl строится из test.jsonl (поля gender_imitation / style_imitation),
  #    подсчёт — обычный author_score.py с теми же тремя адаптерами.
  python imitation_shift.py --scored data/author_profiling/gender_imitation_scored.jsonl \
      --trait gender --out data/author_profiling/imitation_gender_report.json

### Вспомогательные файлы

- `models/lora/gender.json` — `{"female": ..., "male": ..., "control": ...}`.
- `data/author_profiling/prepared/gender/{female,male,control}/{train,valid,test}/texts.txt`
  и `meta.json` (списки id для сопоставления со сплитами исходного jsonl).
- `author_markers.py` — ядро: построение матрицы «основа × автор», G_A/G_B, D,
  перестановочный тест, BH-коррекция, CSV карточки.
- `theory_lexicons.py` / `evaluate_theory.py` — ручные адаптации
  Newman et al. (2008) и Pennebaker & Stone (2003) на русском; заполнители,
  не замена экспертной оценки.
- `imitation_shift.py` — парный отчёт: сдвиг оценки того же автора от
  естественного текста к имитации (с контролем без гендерной имитации).

### Пилотные результаты (пациент: gender, 60 текстов на полюс)

- Три адаптера `DeepPavlov/rubert-base-cased` (female/male/control), 2 эпохи,
  val loss 2.86 / 3.03 / 3.02, XPU fp32. Обучающие корпуса — только
  `no_any_imitation`, выровнены по числу авторов и возрасту.
- На валидации порог |D| с семейной поправкой оказался 3.61; при 60 текстах
  на полюс ни один основ не прошёл ни этот порог, ни BH q<0.05. Это низкая
  мощность пилота, а не доказательство отсутствия различий: для основного
  прогона уберите `--limit` и добавьте повторы с разными seed.
- Парная имитация дала ожидаемый сдвиг: 40 авторов, средняя разница
  `(S_female - S_male)` между имитацией и естественным текстом 0.032,
  70% авторов в ожидаемую сторону, точный тест знаков p=0.017,
  перестановочный p=0.013. Контроль (смена стиля без гендерной имитации):
  0.003, p=0.875; сдвиг слабее, чем при имитации. Это наиболее сильный
  эмпирический результат пилота: метод чувствителен к известному изменению
  речевого паттерна одного и того же автора.
- Возрастной пилот (young/old/control, по 30 текстов на полюс): три адаптера
  обучены, val loss 3.16 / 3.24 / 3.19; значимых маркеров и обогащения
  категориями Pennebaker & Stone на этом объёме также нет. Порог |D| = 1.81.
- Все метрики пилота: `data/author_profiling/experiment_summary.json`.

Пути на Windows: переводятся слешем. При запуске в Git Bash/Shift-JIS-окружении
используйте `/c/Users/...` или `--` отдельно от путей.

## Прочие режимы

(старый README содержится выше; здесь дополнение)

- `result.jsonl`: слова с `lp`, `lp_sum`, `n_sub`, `odd`, `D`, `z`, `flag`, `pred_colors`; `phrases`; `cards`.
- `cards.csv` (разделитель `;`, UTF-8 с BOM): машинные поля карточки. Поля эксперта пустые. Пересекающиеся кандидаты склеиваются в одну цитату; основной цвет у сигнала, который сильнее превысил свой порог, остальное уходит в доп. коды.
- `domain_vocab.csv`: формы, прошедшие игнор-лист, по среднему z.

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
