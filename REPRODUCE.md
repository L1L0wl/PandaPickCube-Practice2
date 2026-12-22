# Воспроизведение практики 2

Эксперименты выполнены локально в Ubuntu 24.04 под WSL2. Использованы Python 3.12, NVIDIA GeForce RTX 3050 Ti Laptop с 4 ГБ памяти, CUDA, JAX 0.6.2, MuJoCo и MJX 3.5.0, Playground 0.1.0, RSL-RL 5.0.1 и PyTorch 2.8.0. Рендеринг видео выполнялся через OSMesa. Для расчётов использовано изолированное окружение Python. Версии PyTorch и RSL-RL выбраны с учётом зависимостей CUDA и интерфейса MLPModel. [Точные версии](requirements-lock.txt) сохранены из рабочего окружения.

## Установка

Команды выполняются в Bash из корня полученной работы на машине с совместимой NVIDIA GPU и работающей CUDA. Для исходной конфигурации нужны 4 096 параллельных сред. На компьютере без CUDA скрипт курса автоматически выберет меньше сред. Такой запуск потребует отдельной базовой серии для сравнения.

```bash
set -euo pipefail
sudo apt-get update
sudo apt-get install -y git ffmpeg python3.12-venv libosmesa6 libgl1 libglfw3 fonts-dejavu-core
python3.12 -m venv "$HOME/venvs/panda2"
source runtime.sh
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pip check
```

Для практики 2 использован учебный проект ap-physicalai-1. Его версия указана в [плане](PLAN.md). Следующая команда получает учебные скрипты отдельно от результатов. Папка `course` и файлы учебного проекта должны отсутствовать. Понадобится доступ к серверу исходников курса.

```bash
git clone https://git@git.sourcecraft.dev/practicum/ap-physicalai-1.git course
git -C course checkout --detach 70ea0fe0e039846126bd0f87f38738b710a0d515
cp course/{train.py,inference.py,config.py,device_utils.py} .
sha256sum --quiet -c checks/course_sources.sha256
```

Playground использует модель Franka из MuJoCo Menagerie. Если каталог ещё отсутствует, достаточно скачать подкаталог одной руки с закреплённой ревизией. Подготовьте модель до запуска тестов, чтобы при создании среды не скачивать полную коллекцию роботов.

```bash
assets="$VIRTUAL_ENV/lib/python3.12/site-packages/mujoco_playground/external_deps/mujoco_menagerie"
if [ ! -d "$assets" ]; then
  git init -q "$assets"
  git -C "$assets" sparse-checkout init --cone
  git -C "$assets" sparse-checkout set franka_emika_panda
  git -C "$assets" remote add origin https://github.com/google-deepmind/mujoco_menagerie.git
  git -C "$assets" fetch --depth=1 --filter=blob:none origin 1b86ece576591213e2b666ebf59508454200ca97
  git -C "$assets" checkout --detach FETCH_HEAD
fi
python -c "import torch,jax; print(torch.cuda.is_available(),jax.devices())"
python -m pytest -q course/tests
```

## Проверка готовых результатов

Из корня распакованного комплекта выполнить следующие команды. Проверять контрольные суммы следует до изменения файлов. Скрипт `verify.py` сверяет чекпоинты, строки обучения, значения TensorBoard, данные инференса, параметры стартов, результаты повторов и длину видео.

```bash
sha256sum --quiet -c SHA256SUMS
python verify.py
tensorboard --logdir results --host 127.0.0.1 --port 6006
```

В браузере откройте `http://127.0.0.1:6006`, выберите график `Train/mean_reward` и оставьте запуски `baseline` и `max_iters_500`. Переключите ось X на Step. Команда Ctrl+C в терминале завершает TensorBoard. В отчёте показаны эти же точки и отдельно среднее за 20 последних итераций.

Чтобы повторить все 50 оценочных эпизодов, запустите следующий блок из корня комплекта после установки. Он создаёт рядом отдельную копию для проверки. Каталог panda2-replay должен отсутствовать.

```bash
mkdir ../panda2-replay
cp -r *.py PLAN.md checkpoints results ../panda2-replay/
( cd ../panda2-replay && python3 motion.py && python3 verify.py )
```

Во всех пяти строках ожидается `10 matched of 10`. Сравниваются флаги подъёма и успеха, а также награда и конечная ошибка с точностью исходного журнала. В другой аппаратной или программной среде возможны численные расхождения.

Для просмотра готовой политики без нового обучения достаточно одной команды из корня с учебными скриптами. При проверке другого запуска подставить его папку и последний номер чекпоинта. У `max_iters_500` номер 499, у остальных — 1000.

```bash
python3 inference.py --checkpoint checkpoints/baseline/model_1000.pt --episodes 10 --record baseline_check.mp4
```

## Повтор обучения

Для повторного запуска нужен новый каталог. Исходные результаты сохраняются отдельно, чтобы исключить смешивание событий TensorBoard и повторное использование весов.

```bash
src="$PWD"
mkdir ../panda2-rerun
cp train.py inference.py config.py device_utils.py series.py motion.py figures.py verify.py compare_video.py PLAN.md runtime.sh ../panda2-rerun/
cd ../panda2-rerun
mkdir results
cp "$src/results/plan_created.txt" results/
source runtime.sh
python3 -u series.py
python3 motion.py
python3 verify.py
python3 figures.py
```

Можно запускать опыты отдельно, например `python3 series.py baseline max_iters_500`. Для полного отчёта требуются все пять запусков. В `series.py` у каждого варианта своя папка `runs/<имя>`. В неё копируются файлы курса. Для изменения веса добавляется ровно одна строка между настройкой MJX и вызовом `registry.load` в копии `train.py`. Указанные в отчёте команды выполняются из соответствующих папок. Файлы инференса всегда исходные.

Обучение начинается с новой политики в каждом опыте. Семя среды обучения задано как 1, для проверки используются 42–51. Учебный скрипт не фиксирует отдельно генератор PyTorch перед созданием сетей. Повторное обучение может дать иные веса и показатели. Для точного сравнения полученных политик сохранены модели и полные результаты. При прерывании незавершённый запуск следует сохранить отдельно и повторить в новой папке.

`motion.py` повторяет оценку штатной функцией `rollout_single_episode` и записывает траектории с шагом в пять действий. В массиве `trace_5_steps` хранятся шаг, координаты центра куба X, Y, Z и ошибка до цели в метрах. Проверка финальной ошибки, момента подъёма и максимальной высоты использует все шаги. Эти повторы не увеличивают размер оценочной выборки.

## Показ и структура комплекта

Из корня распакованного репозитория откройте [REPORT.html](REPORT.html) в браузере. Для просмотра не требуются Python, видеокарта или запуск симулятора. Рядом со страницей должны оставаться папки с графиками и видео. На GitHub основным документом служит [README.md](README.md).

В комплекте лежат сценарии экспериментов и замеров. Четыре исходных скрипта Практикума подключаются на этапе установки из закреплённой версии проекта. Модели и данные пяти завершённых запусков хранятся локально в репозитории. Личные пути в текстовых журналах заменены на $HOME и относительные пути. Из журналов удалены управляющие коды цвета терминала. Значения метрик сохранены.

Скрипт `compare_video.py` нужен только для сборки дополнительного демонстрационного ролика из пяти уже проверенных записей. Запускайте его в каталоге повторного опыта командой `python3 compare_video.py`, когда каждый из десяти эпизодов каждого запуска длился 150 действий. Если новая политика вышла за границы сцены раньше, сверяйте фактические длительности эпизодов перед монтажом. В папке с готовыми результатами ролик уже есть.
