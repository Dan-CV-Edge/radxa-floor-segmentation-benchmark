# Сегментация пола на Radxa Cubie A7A

Сравнение четырёх режимов LR-ASPP для семантической навигации на Allwinner A733. Эксперимент проведён 29 ноября 2026 года. Каждый режим обработал 596 кадров, полученных четырьмя воспроизведениями одной записи из 149 стереопар. Конвейер работал без превью.

| Режим | Кадр/с | p95 кадра, мс | Пустых масок | Вт | Дж/кадр |
|---|---:|---:|---:|---:|---:|
| Floor 224 | 10,72 | 110,1 | 68 | 7,00 | 0,653 |
| Floor 256 | 9,87 | 117,2 | 20 | 7,25 | 0,734 |
| Floor 512 | 4,86 | 216,7 | 96 | 7,26 | 1,494 |
| Floor 224 → 256 | 9,90 | 154,2 | 28 | 7,31 | 0,738 |

Для испытаний в движении выбран Floor 256. Он реже терял маску и имел меньшую задержку на сложных кадрах, чем режим с резервным вызовом. IoU с Floor 512 означает согласие с моделью. Ручная разметка пола для этой записи отсутствует.

- [Методика и выводы](docs/experiment-2026-11-29.txt)
- [Результаты замеров](results/energy/comparison.json)
- [Сравнение масок и задержки](results/quality/report.json)
- [Лог ваттметра](results/energy/UM34C2911.csv)

Для пересчёта энергии на ПК нужны Python и NumPy:

    python scripts/integrate_meter.py results/energy/UM34C2911.csv results/energy/intervals.json results/energy/power.json
    python scripts/summarize_energy.py results/energy --meter-results results/energy/power.json --quality results/quality/report.json

Для повторного прогона на Radxa скрипты из scripts/ размещаются в каталоге стенда segmentation с исходной раскладкой. Понадобятся соседний neural_refinement с модулями захвата, ректификации, стерео и калибровкой, SDK VIPLite, модели Floor и детектор, а также запись в results/motion15_signal_20261129/input.npz. Контрольная сумма записи указана в results/energy/manifest.json. Перед запуском можно выполнить python3 energy_benchmark.py --check --output results/energy_repeat.
