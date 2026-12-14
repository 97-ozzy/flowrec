# Запуск текстовых рекомендаций FlowRec

Один YAML задаёт датасет, Qwen, каталог, обучение и оценку для SFT, SFT → Trajectory Balance и совместного обучения. Базовая конфигурация использует Amazon Reviews’23 Movies and TV и train-популярность. [Конфиг](../configs/text_movies_tv.yaml) · [Исходные данные](https://amazon-reviews-2023.github.io/#basic-statistics)

Для сборки из Python используйте `prepare_text_data` и `build_text_model` из `flowrec.text_rec`. Загрузчики данных, модель и метод обучения передаются в `Trainer` отдельно. Для оценки ранжирования метод можно обернуть в `TextExperimentMethod`. CLI использует те же функции подготовки данных и модели. [Пример SFT через Python API](../examples/qwen_sft_example.ipynb)

## Данные и пилот

Укажите `data.reviews_path` и `data.metadata_path`. Пути в YAML разрешаются относительно каталога конфига. Поддерживаются входы Amazon, которые читает `AmazonReviewDataModule`, включая JSONL.GZ и Parquet. Для первого прогона возьмите небольшой воспроизводимый поднабор или укажите `data.catalog_allowlist` с одним `parent_asin` на строку. Убедитесь, что после фильтрации и k-core остались все три сплита. Для короткого прогона задайте `training.max_steps` и `evaluation.max_batches` в копии YAML. Для точного ранжирования на малом каталоге установите `evaluation.beam_width: null`. Для KL и JS установите `evaluation.distribution_batches` в число батчей с полным скорингом каталога.

Все три режима используют одинаковые данные и конфиг. Для каждого запуска сохраняются границы сплитов, хеши сплитов и текстового каталога, статистика исключённых названий и контрольные точки. При оценке и переходе из SFT в GFlowNet раннер сверяет модель, токенизатор, каталог и сплиты с checkpoint.

## Подготовка полного датасета на CPU

Для полного архива отзывов добавьте в YAML `data.processed_cache_dir: ../data/processed/movies-text`. В отдельной Slurm-задаче без GPU запустите раннер с `--mode prepare --device cpu --output experiments/movies-prepare` и тем же `--config`, который будет использоваться при обучении. Подготовка сохранит токенизированный каталог и готовые сплиты. Для GPU-задачи добавьте `--require-prepared`. При отсутствующем или несовместимом кеше запуск завершится до загрузки весов. [Запуск задач ВШЭ](https://hpc.hse.ru/instructions/run) · [HPC TaskMaster](https://hpc.hse.ru/instructions/taskmaster)

## Одна GPU cHARISMa

Из окружения с PyTorch/CUDA и зависимостями из `requirements.txt` запускайте команду внутри Slurm. Пример для первого SFT-прогона из корня репозитория. Выберите очередь и проект по своему доступу. Для узла без BF16 укажите `training.amp_dtype: float16` в YAML. Конфиг использует полное дообучение Qwen и сохраняет состояние AdamW, поэтому память GPU и место для чекпойнтов стоит проверить на пилоте. Для автономного запуска задайте `model.pretrained` как путь к заранее подготовленному локальному snapshot. [Запуск задач ВШЭ](https://hpc.hse.ru/instructions/run) · [Запрос GPU](https://hpc.hse.ru/instructions/run-advanced) · [Python-окружения](https://hpc.hse.ru/instructions/python/anaconda)

```bash
sbatch --partition="$PARTITION" --account="$PROJECT" --gpus=1 \
  --cpus-per-task=4 --time=00:30:00 --wrap='python scripts/run_text_rec.py --mode sft --config configs/text_movies_tv.yaml --output runs/movies-sft --device cuda'
```

Следующие команды выполняются внутри выделенной Slurm-задачи. Каждому запуску нужен отдельный каталог для результатов.

```bash
python scripts/run_text_rec.py --config configs/text_movies_tv.yaml --mode gflow \
  --checkpoint runs/movies-sft/best.pt --output runs/movies-tb --device cuda
python scripts/run_text_rec.py --config configs/text_movies_tv.yaml --mode joint \
  --output runs/movies-joint --device cuda
python scripts/run_text_rec.py --config configs/text_movies_tv.yaml --mode eval \
  --checkpoint runs/movies-joint/best.pt --split test --output runs/movies-eval --device cuda
```

Режим `gflow` инициализирует веса из SFT и оптимизирует выбранную GFlowNet-цель. `joint` стартует от указанной базовой модели с `CE + gflow.weight × L_GFlowNet`. Для текстового каталога доступны `gflow.objective: tb` (по умолчанию) и `subtb`. `gflow.sampler: random` отбирает объекты по всему каталогу, `policy` запускает пакетный ancestral sampling с KV cache. Режим `eval` принимает checkpoint любого из трёх режимов. Для продолжения с новой эпохи используйте `--resume` с `last.pt` или `epoch_N.pt`, увеличенным бюджетом обучения и новым каталогом результатов. Позиция внутри эпохи и состояние генераторов случайных чисел не восстанавливаются.

## Совместное обучение SFT + SubTB

[Пример Qwen SFT + SubTB](../examples/qwen_sft_subtb_example.ipynb) собирает пайплайн через Python API. В нём `GFN_WEIGHT = 0.005` задаёт коэффициент SubTB в общей цели, а `SUBTB_LENGTH_WEIGHT = 1.0` даёт равный вес каждому участку. Кандидаты генерируются текущей моделью. SubTB суммирует квадраты ошибок баланса по всем непрерывным участкам названия до EOS. Потоки вычисляются из train-популярности по дереву каталога, как в варианте `log R_p` из статьи. [Flower, §3.3–3.4](https://arxiv.org/html/2503.07377v3#S3.SS4)

Для запуска того же метода через CLI выберите `--mode joint` и укажите параметры ниже в YAML. При `subtb_reduction: sum` вклад SubTB зависит от количества траекторий и их длины, поэтому сравнивайте значения веса на одинаковых настройках батча и сэмплирования.

```yaml
gflow:
  objective: subtb
  weight: 0.005
  subtb_lambda: 1.0
  subtb_reduction: sum
  subtb_max_length: null
  sampler: policy
  num_samples: 1
  include_target: false
reward:
  name: popularity
```

## Готовые SASRec scores

Запустите `--mode export-contexts --split train` с тем же YAML. Получите `contexts.jsonl` с упорядоченной историей в raw item IDs и `sasrec_manifest.json` с идентификаторами строк и столбцов. Строки связываются по raw user ID, позиции цели и SHA-256 упорядоченной истории, реально попавшей в prompt. Учитель должен использовать историю с той же временной границей и документированным усечением. Для матрицы `full_train_logits.npy` укажите фактический порядок её строк и столбцов и заполните `teacher_checkpoint`. Манифест должен описывать SASRec, обученный на train этого протокола. Раннер проверяет заявленную provenance, а также форму, покрытие каталога и соответствие контекстов при чтении.

```yaml
reward:
  name: sasrec
  temperature: 1.0
  train:
    logits: ../artifacts/full_train_logits.npy
    manifest: ../artifacts/sasrec_manifest.json
```

Для KL и JS относительно персонализированного reward добавьте `reward.val` и/или `reward.test` с матрицами для соответствующих историй от того же train-only teacher. При отсутствии этих матриц KL и JS сравниваются с train-популярностью, а `distribution_reward` указывает источник сравнения. HR, NDCG, coverage, энтропии и fairness считаются по завершённым item IDs.
