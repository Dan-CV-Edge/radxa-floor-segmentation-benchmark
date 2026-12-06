# radxa-floor-segmentation-benchmark

На Radxa Cubie A7A сравнили RGB, Gray×3 и Gray×1 в INT16 и UINT8 с основной Floor 256 на CPU. Gray×1 уменьшила вход в три раза. При близком к Gray×3 IoU задержка сегментации снизилась с 27,45 до 21,53 мс в INT16 и с 16,83 до 10,90 мс в UINT8. [Эксперименты на NPU](docs/floor-npu-report.md) · [Сводка и покадровые замеры Gray×1](results/floor_gray1_from_night/radxa_npu)

В 24 повторных запусках отдельные таймеры показали, что на подготовку входа приходится 92–98% выигрыша Gray×1. [Отчёт, график и покадровые замеры](results/floor_gray_profile)

Позднее формирование трёх каналов сохранило входные тензоры и маски на всех 1 998 кадрах ADE20K. Медианная задержка снизилась на 1,91 мс в INT16 и на 2,70 мс в UINT8. Переход на Gray×1 дал ещё 4,90 и 4,79 мс соответственно. [Сравнение A/B/C и покадровые замеры](results/floor_gray_abc)

Парный эксперимент RGB и Gray×3 с FP32 и INT8 описан в [отчёте по ручной разметке ADE20K](docs/floor-pair-report.md). [Команды воспроизведения](docs/floor-pair-reproduction.md)

## Исходный эксперимент Floor 224 / 256 / 512

На Radxa Cubie A7A сравнили четыре режима: Floor 224, Floor 256, Floor 512 и Floor 224 с резервным вызовом Floor 256. Каждый режим обработал по 596 кадров на одной и той же записи с движением стереокамеры. Для дальнейших испытаний выбрали Floor 256: 9,87 кадра/с, p95 задержки 117 мс, 0,734 Дж на кадр и 20 полностью пустых масок против 68 у Floor 224. Сравнение по IoU показывает согласие с маской Floor 512. Для оценки точности по реальному полу нужна ручная разметка.

| Режим | Кадр/с | p95 кадра, мс | Пустых масок | Вт | Дж/кадр |
|---|---:|---:|---:|---:|---:|
| Floor 224 | 10,72 | 110,1 | 68 | 7,00 | 0,653 |
| Floor 256 | 9,87 | 117,2 | 20 | 7,25 | 0,734 |
| Floor 512 | 4,86 | 216,7 | 96 | 7,26 | 1,494 |
| Floor 224 → 256 | 9,90 | 154,2 | 28 | 7,31 | 0,738 |

![Сравнение четырёх режимов сегментации пола на Radxa: FPS, задержка, стабильность маски, энергопотребление и IoU](docs/floor-segmentation-benchmark.png)

- [Методика и выводы](docs/experiment-2026-11-29.txt)
- [Результаты замеров](results/energy/comparison.json)
- [Сравнение масок и задержки](results/quality/report.json)
- [Лог ваттметра](results/energy/UM34C2911.csv)

Для пересчёта энергии на ПК нужны Python и NumPy:

    python scripts/integrate_meter.py results/energy/UM34C2911.csv results/energy/intervals.json results/energy/power.json
    python scripts/summarize_energy.py results/energy --meter-results results/energy/power.json --quality results/quality/report.json

Для повторного прогона на Radxa скрипты из scripts/ размещаются в каталоге стенда segmentation с исходной раскладкой. Понадобятся соседний neural_refinement с модулями захвата, ректификации, стерео и калибровкой, SDK VIPLite, модели Floor и детектор, а также запись в results/motion15_signal_20261129/input.npz. Контрольная сумма записи указана в results/energy/manifest.json. Перед запуском можно выполнить python3 energy_benchmark.py --check --output results/energy_repeat.
