# Как запустить SFT Qwen на cHARISMa ВШЭ

Код клонируем прямо в `~/flowrec-git`. Для первого знакомства можно запустить короткий тест на синтетических данных. Для обучения на **Amazon Reviews 2023 Movies and TV** сначала готовим данные на CPU, затем запускаем SFT на GPU с готовым кешем.

## 1. Подключиться и клонировать репозиторий

На своём компьютере подставь логин cHARISMa и путь к ключу. [Инструкция ВШЭ по SSH](https://hpc.hse.ru/instructions/ssh)

```powershell
ssh -p 2222 -i "C:\путь\к\auth_key.pem" ТВОЙ_ЛОГИН@cluster.hpc.hse.ru
```

На кластере:

```bash
cd ~

git clone --depth 1 --sparse --filter=blob:none \
  --branch docs/text-recommendation-plan \
  https://github.com/97-ozzy/flowrec.git flowrec-git

cd ~/flowrec-git
git sparse-checkout set flowrec configs examples scripts
git log -1 --oneline
```

Все команды дальше выполняй из `~/flowrec-git`. Если клон уже есть, перейди в него и выполни `git pull --ff-only`. Для полного архива проверь квоту: если веса, данные, кеш и чекпойнты не помещаются в домашний каталог, вынеси их на `/scratch` и укажи абсолютные пути в конфиге. [Ветка FlowRec](https://github.com/97-ozzy/flowrec/tree/docs/text-recommendation-plan) · [Рабочие каталоги ВШЭ](https://hpc.hse.ru/software/system/workspaces)

## 2. Установить зависимости и скачать Qwen

Эти команды выполняются на login-узле, поскольку вычислительные узлы работают без интернета. Если окружение `flowrec-sft` уже создано, пропусти `conda create`. [Python-окружения ВШЭ](https://hpc.hse.ru/instructions/python/anaconda) · [PyTorch 2.6.0](https://pytorch.org/get-started/previous-versions/#v260)

```bash
module load python
conda create -y -n flowrec-sft python=3.11 pip
conda activate flowrec-sft

python -m pip install torch==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124

python -m pip install -r requirements.txt nbconvert
```

Скачай веса и токенизатор, если их ещё нет в `models/qwen`. [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen2.5-1.5B-Instruct",
    revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    local_dir="models/qwen",
)
PY

ls -lh models/qwen/model.safetensors models/qwen/tokenizer.json
```

## 3. Короткий тест на синтетических данных

Этот шаг можно пропустить, если Qwen уже успешно обучалась в том же окружении. Ноутбук сам создаёт маленький каталог. Четыре батча в этом запуске дают один шаг оптимизатора.

Если GPU не поддерживает BF16, выставь `AMP_DTYPE = "float16"` в экспортированном скрипте перед отправкой. Если у тебя несколько проектов, укажи в `sbatch` свой `--account=ID_ПРОЕКТА`. [Ноутбук](https://github.com/97-ozzy/flowrec/blob/docs/text-recommendation-plan/examples/qwen_sft_example.ipynb) · [Запуск задач на ВШЭ](https://hpc.hse.ru/instructions/run)

```bash
(
  set -e
  python -m nbconvert --to python examples/qwen_sft_example.ipynb

  sed -i \
    -e 's|^MODEL_DIR = .*|MODEL_DIR = Path("models/qwen")|' \
    -e 's|^MAX_STEPS = .*|MAX_STEPS = 4|' \
    -e 's|^MAX_EVAL_BATCHES = .*|MAX_EVAL_BATCHES = 1|' \
    examples/qwen_sft_example.py

  sbatch --job-name=qwen-sft-smoke --gpus=1 --cpus-per-task=4 \
    --time=00:20:00 --output=slurm-%j.out \
    --wrap='module load python && conda run --no-capture-output -n flowrec-sft python -u examples/qwen_sft_example.py'
)
```

Сохрани номер задачи. Как проверить статус и результаты, описано в разделе 7.

## 4. Скачать Amazon Movies and TV и создать конфиги

На login-узле скачай отзывы и метаданные, если этих файлов ещё нет. [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/#basic-statistics)

```bash
mkdir -p data/raw

curl -fL -o data/raw/Movies_and_TV.jsonl.gz \
  https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Movies_and_TV.jsonl.gz

curl -fL -o data/raw/meta_Movies_and_TV.jsonl.gz \
  https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Movies_and_TV.jsonl.gz
```

Создай два конфига с одинаковыми данными и одним кешем:

- **`movies_sft_pilot.yaml`** — до 100 обучающих батчей и пяти батчей на каждый оценочный сплит.
- **`movies_sft_full.yaml`** — до 500 эпох, `patience = 20`, полная валидация после каждой эпохи и выбор чекпойнта по `NDCG@5`. Из Flower берём `lr = 0.0003` и эффективный batch size 128. На одной GPU это батч из одного примера и накопление на 128 батчах. [Параметры Flower](https://arxiv.org/html/2503.07377v3#S4.SS1.SSS4)

```bash
python - <<'PY'
from pathlib import Path
import yaml

root = Path.cwd()
cfg = yaml.safe_load(
    (root / "configs/text_movies_tv.yaml").read_text(encoding="utf-8")
)

cfg["data"].update(
    reviews_path=str(root / "data/raw/Movies_and_TV.jsonl.gz"),
    metadata_path=str(root / "data/raw/meta_Movies_and_TV.jsonl.gz"),
    processed_cache_dir=str(root / "data/processed/movies-text"),
    max_history_len=10,
    batch_size=1,
    eval_batch_size=1,
)
cfg["model"].update(pretrained=str(root / "models/qwen"), revision=None)
cfg["training"].update(
    max_epochs=1,
    max_steps=100,
    monitor="val/ndcg@5",
    monitor_mode="max",
    save_last=False,
)
cfg["evaluation"]["max_batches"] = 5

(root / "configs/movies_sft_pilot.yaml").write_text(
    yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
)

cfg["optimizer"]["lr"] = 0.0003
cfg["training"].update(
    max_epochs=500,
    max_steps=None,
    gradient_accumulation_steps=128,
    validate_every_epochs=1,
    early_stopping_patience=20,
    save_best=True,
    save_last=True,
)
cfg["evaluation"]["max_batches"] = None

(root / "configs/movies_sft_full.yaml").write_text(
    yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
)
PY
```

## 5. Один раз подготовить данные на CPU

Задача читает отзывы, токенизирует названия и сохраняет готовые сплиты. Лимит в 100 батчей применяется к SFT, поэтому подготовка даже для пилота читает весь архив. Запускаем её **без запроса GPU**. [HPC TaskMaster](https://hpc.hse.ru/instructions/taskmaster)

```bash
sbatch --job-name=movies-prepare --cpus-per-task=2 \
  --time=02:00:00 --output=slurm-%j.out \
  --wrap='module load python && conda run --no-capture-output -n flowrec-sft python -u scripts/run_text_rec.py --mode prepare --device cpu --config configs/movies_sft_pilot.yaml --output "experiments/movies-prepare-$SLURM_JOB_ID"'
```

Дождись `COMPLETED` и `ExitCode 0:0`. В логе должна появиться строка `Prepared text data in ...`. Пилот и полный прогон используют этот кеш. При изменении исходных файлов или правил разбиения подготовку нужно повторить.

## 6. Запустить SFT на GPU

Сначала отправь пилот. Флаг `--require-prepared` проверяет наличие подходящего кеша до загрузки Qwen.

```bash
sbatch --job-name=qwen-movies-pilot --gpus=1 --cpus-per-task=4 \
  --time=02:00:00 --output=slurm-%j.out \
  --wrap='module load python && conda run --no-capture-output -n flowrec-sft python -u scripts/run_text_rec.py --mode sft --device cuda --config configs/movies_sft_pilot.yaml --output "experiments/qwen-movies-pilot-$SLURM_JOB_ID" --require-prepared'
```

После успешного пилота отправь полный прогон. `24:00:00` — пример лимита задачи. Выбери его по правилам очереди и измеренному времени обучения. Чтобы записался `last.pt`, задача должна успеть завершить хотя бы одну эпоху с валидацией. [Параметры Slurm на ВШЭ](https://hpc.hse.ru/instructions/run)

```bash
sbatch --job-name=qwen-movies-full --gpus=1 --cpus-per-task=4 \
  --time=24:00:00 --output=slurm-%j.out \
  --wrap='module load python && conda run --no-capture-output -n flowrec-sft python -u scripts/run_text_rec.py --mode sft --device cuda --config configs/movies_sft_full.yaml --output "experiments/qwen-movies-full-$SLURM_JOB_ID" --require-prepared'
```

Обучение остановится после **20 валидаций подряд без улучшения `NDCG@5`** или по достижении 500 эпох. Если Slurm остановит задачу по времени, добавь к следующему запуску `--resume путь/к/last.pt`. С новым номером задачи команда создаст новый каталог результатов.

## 7. Проверить статус и результаты

Подставь номер из `Submitted batch job`:

```bash
JOB_ID=4625223  # замени на номер своей задачи

squeue -j "$JOB_ID"
sacct -j "$JOB_ID" --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -n 80 "slurm-$JOB_ID.out"
```

`PD` означает ожидание, `R` — выполнение. Если `squeue` пуст, проверь итог в `sacct`. Успешный запуск даёт `COMPLETED` и `ExitCode 0:0`.

Результаты Amazon-прогона будут в `experiments/qwen-movies-pilot-ID` или `experiments/qwen-movies-full-ID`:

- `training.jsonl` — ход обучения и метрики validation.
- `best.pt` — лучший чекпойнт по `NDCG@5`.
- `last.pt` — состояние для продолжения полного прогона.
- `test_metrics.json` — итоговые метрики на test, включая `NDCG@5` и `NDCG@10`.

Синтетический SFT уже прошёл на cHARISMa. Подготовку на CPU и обучение из кеша проверили локально. Время подготовки полного Amazon-архива и время эпохи на кластере ещё нужно измерить.