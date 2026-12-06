# Воспроизведение RGB / Gray×3

Команды выполняются из корня репозитория. Данные и веса хранятся вне Git, артефакты прогона сохраняются в `results/floor_pair`. Набор ADEChallengeData2016 доступен у авторов. SHA-256 локального архива `7ff1be44964418441f542a7cc1e1a650e7dc0fc275f5d23252bc9bbdbc977b29`. [MIT Scene Parsing Benchmark](https://sceneparsing.csail.mit.edu/)

## ПК с CUDA

В исходном прогоне использованы Python 3.12.10, CUDA-сборки torch 2.10.0+cu128 и torchvision 0.25.0+cu128, ONNX 1.23.2, ONNX Runtime 1.32.0, Pillow 12.3.0, NumPy 2.5.1 и OpenCV 5.1.0.

```powershell
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install onnx==1.23.2 onnxruntime==1.32.0 Pillow==12.3.0 numpy==2.5.1 opencv-python-headless==5.1.0.95
$data = (Get-Item -LiteralPath '..\модели и датасеты\datasets\ADEChallengeData2016').FullName
$out = 'results/floor_pair'
python scripts/floor_pair.py prepare --data $data --output $out
python scripts/floor_pair.py train --data $data --output $out --color rgb
python scripts/floor_pair.py train --data $data --output $out --color gray3
python scripts/floor_pair.py export --data $data --output $out
python scripts/evaluate_floor_pair.py --data $data
python scripts/evaluate_floor_pair.py --data $data --diagnose-rgb-ptq
$recording = (Get-Item -LiteralPath '..\конвейер с сегментацией\results\motion15_signal_20261129\input.npz').FullName
python scripts/benchmark_floor_pair.py --input $recording --output "$out/pc" --quality "$out/quality.csv"
```

Для короткой проверки скопируйте `train.csv`, `validation.csv` и `calibration.csv` в отдельную папку, передайте её как `--output` и добавьте к трём командам `train`, `train`, `export` параметры `--smoke --weights weights/floor_pair/smoke`. Пробный этап делает один шаг обучения на 24 изображениях, проверяет выходы на восьми валидационных кадрах и сохраняет наложения. Параметры основной серии записаны в `protocol.json`.

Веса ImageNet MobileNetV3-Large V1 имеют SHA-256 `8738ca797c879b547d18bbd15da5736ff2557b2036a9af72225393ca61759a04`. Все четыре ONNX имеют вход FP32 NCHW `1×3×224×384` и два FP32-логита на выходе. Артефакты INT8 используют Q/DQ, поэтому выход уже деквантизован. Результат определяется знаком разности логитов после билинейного восстановления до оригинальных размеров. Запуск пишет профиль фактических операторов. Список калибровки общий для двух цветов, вход подготавливается способом соответствующей модели.

## Radxa Cubie A7A

После восстановления SSH скопируйте репозиторий со скриптами и четыре файла `weights/floor_pair/{rgb,gray3}_{fp32,int8}.onnx` в одну и ту же рабочую папку на плате. Для запуска нужен Python 3.11+ с NumPy, Pillow, OpenCV и ONNX Runtime для ARM64. Команда из рабочей папки на Radxa.

```bash
python3 scripts/benchmark_floor_pair.py \
  --input /home/radxa/vkr/pipelines/segmentation/results/motion15_signal_20261129/input.npz \
  --output results/floor_pair/radxa --cooldown 15
```

Исполнитель задан явно как ORT CPU. Проверьте `operators` в `environment.json` для установленных на ARM64 ядер и наличие целочисленной свёртки в профиле. Декодированный левый кадр берётся из той же последовательности из 149 MJPEG-стереопар. В сквозной интервал входят преобразование в ЧБ, изменение размера, нормализация, инференс и восстановление маски. Декодирование записи сделано один раз перед серией. Каждая конфигурация проходит три повтора с циклически меняющимся порядком, по 20 кадров прогрева перед каждым повтором. Сырые задержки и пропуски сохраняются в `frames.csv`, частоты и температуры по краям интервала в `hardware_state.json`.

Чтобы получить качество непосредственно с CPU Radxa, перенесите также ADEChallengeData2016 и списки из `results/floor_pair`, затем запустите `python3 scripts/evaluate_floor_pair.py --data datasets/ADEChallengeData2016 --output results/floor_pair/radxa_quality`. Профиль проверяет фактическое исполнение `QLinearConv` до начала теста.

Если подключён UM34C, запишите непрерывный экспорт ваттметра, включая начало и конец всей серии. Следующая команда задаёт частоту источника 5 Гц всем конфигурациям. Замените описание интервала измерения фактическим значением, сохраните исходный CSV и часовой сдвиг часов ваттметра относительно платы.

```bash
python3 scripts/benchmark_floor_pair.py \
  --input /home/radxa/vkr/pipelines/segmentation/results/motion15_signal_20261129/input.npz \
  --output results/floor_pair/radxa_energy --fps 5 --passes 2 --cooldown 15 \
  --energy-source 'UM34C, вход питания платы, интервал указан в логе ваттметра'
python3 scripts/integrate_meter.py results/floor_pair/radxa_energy/UM34C.csv \
  results/floor_pair/radxa_energy/intervals.json results/floor_pair/radxa_energy/power.json \
  --utc-offset-hours 3 --clock-correction-seconds 0
```

Укажите фактические `--utc-offset-hours` и `--clock-correction-seconds`. Интегратор использует трапеции между отсчётами мощности и делит энергию на число готовых масок. В отчёте о таком прогоне укажите также число пропусков и максимальный интервал между отсчётами мощности.

## Ночное обучение и Gray×1

Путь `$data` указывает на корень ADEChallengeData2016. Скрипт читает опубликованные списки из `results/floor_pair`. Для ночной серии использовали RTX 3060.

```powershell
$night = 'floor_pair_night_bs16_20261206_042101_456'
$gray1 = 'floor_gray1_from_night'
$split = 'results/floor_pair'
foreach ($color in 'rgb', 'gray3') {
  python scripts/floor_pair.py train --color $color --data $data --split $split --output "results/$night" --weights "weights/$night" --batch-size 16 --workers 2 --epochs 150 --patience 20
}
python scripts/floor_pair.py export --data $data --split $split --output "results/$night" --weights "weights/$night" --quantize int16 uint8
python scripts/floor_pair.py train --color gray1 --init-gray3 "weights/$night/gray3.pt" --data $data --split $split --output "results/$gray1" --weights "weights/$gray1" --batch-size 16 --workers 2 --epochs 4 --patience 2
python scripts/floor_pair.py export --color gray1 --fp32-only --data $data --split $split --output "results/$gray1" --weights "weights/$gray1"
```

### Acuity и VIPLite

Импортируйте каждый `*_fp32.onnx` через `pegasus.py import onnx`, затем сгенерируйте inputmeta командой `pegasus.py generate inputmeta`. Подготовьте 100 кадров из `results/floor_pair/calibration.csv` функцией `preprocess(image, color)[None]` из `scripts/floor_pair.py`. Сохраните каждый массив FP32 как `.npy` и запишите пути к ним по одному на строку в `dataset.txt`. В inputmeta используйте базу `TEXT`, `category: undefined`, `layout: nchw`, `reverse_channel: false`, единичное масштабирование, нулевое среднее и `preproc_type: TENSOR` при `add_preproc_node: false`.

Для INT16 используйте `--quantizer dynamic_fixed_point --qtype int16 --algorithm normal`. Для UINT8 используйте `--quantizer asymmetric_affine --qtype uint8 --algorithm kl_divergence`. В обоих случаях вызовите `pegasus.py quantize --iterations 100 --device CPU --with-input-meta inputmeta.yml`, передайте JSON и отдельную копию `.data` для каждого режима. При экспорте `ovxlib` передайте соответствующий `.quantize` и выберите `--dtype quantized --batch-size 1 --target-ide-project linux64 --pack-nbg-unify --optimize VIP9000NANODI_PLUS_PID0X1000003B`. [Руководство Acuity для A7A](https://docs.radxa.com/en/cubie/a7a/app-dev/npu-dev/cubie-acuity-usage)

На Radxa поместите NBG рядом с тестовым `test.csv` и каталогами изображений и масок ADE20K. Назовите двоичные файлы `rgb_int16.nb`, `rgb_uint8.nb`, `gray3_int16.nb`, `gray3_uint8.nb`, `gray1_int16.nb` и `gray1_uint8.nb`. Для сборки требуется VIPLite 2.0. Вызов из корня репозитория.

```bash
sdk="$HOME/ai-sdk/viplite-tina/lib/aarch64-none-linux-gnu/v2.0"
export LD_LIBRARY_PATH="$sdk:/usr/local/lib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=/path/to/npu-test
gcc -O3 -Wall -shared -fPIC -Wl,-z,defs -I"$sdk/inc" \
  scripts/floor_npu_runner.c -L"$sdk" -lNBGlinker -lm -o "$run/floor_npu_runner.so"
python3 scripts/benchmark_floor_npu.py --root "$run" --output "$run/results" \
  --variants rgb_int16 rgb_uint8 gray3_int16 gray3_uint8 gray1_int16 gray1_uint8
```
