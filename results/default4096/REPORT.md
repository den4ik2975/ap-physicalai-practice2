# Сводка по логам Практики 2

Основной разбор экспериментов: [README.md](../../README.md), гипотеза: [HYPOTHESIS.md](../../HYPOTHESIS.md).

## Таблица наблюдений

Время и `mean_reward` взяты из конца лога обучения; SR - доля из 10 эпизодов с финальным расстоянием до цели меньше 5 см (префикс `default4096/` в именах опущен).

| Эксперимент | Изменения в коде | Команда запуска | mean_reward | SR (k/10) | Время | Поведение |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `baseline` | - | `python3 -u train.py --exp_name default4096/baseline` | 1414.14 | 10/10 | 129 мин 33 с | Поднял и доставил куб во всех 10 эпизодах |
| `scale_500` | - | `python3 -u train.py --exp_name default4096/scale_500 --max_iters 500` | 1163.00 | 7/10 | 30 мин 37 с | Поднял в 10/10 эпизодах, доставил в 7/10 |
| `box_target_40` | `env_cfg.reward_config.scales.box_target = 40.0` | `python3 -u train.py --exp_name default4096/box_target_40 --box_target 40` | 1062.88 | 0/10 | 58 мин 50 с | Куб не поднимался со стола |
| `qpos_30` | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` | `python3 -u train.py --exp_name default4096/qpos_30 --robot_target_qpos 30` | 4542.06 | 0/10 | 48 мин 07 с | Куб не поднимался со стола |

## Сравнение 4 запусков с baseline

| Эксперимент | Изменения в коде | Команда запуска | mean_reward | SR (k/10) | d mean_reward | d SR | Поведение |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `baseline` | - | `python3 -u train.py --exp_name default4096/baseline` | 1414.14 | 10/10 | - | - | Поднял и доставил куб во всех 10 эпизодах |
| `scale_500` | - | `python3 -u train.py --exp_name default4096/scale_500 --max_iters 500` | 1163.00 | 7/10 | -251.14 | -3/10 | Поднял в 10/10 эпизодах, доставил в 7/10 |
| `box_target_40` | `env_cfg.reward_config.scales.box_target = 40.0` | `python3 -u train.py --exp_name default4096/box_target_40 --box_target 40` | 1062.88 | 0/10 | -351.26 | -10/10 | Куб не поднимался со стола |
| `qpos_30` | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` | `python3 -u train.py --exp_name default4096/qpos_30 --robot_target_qpos 30` | 4542.06 | 0/10 | +3127.92 | -10/10 | Куб не поднимался со стола |

## Самостоятельный эксперимент

| Эксперимент | Изменения в коде | Команда запуска | mean_reward | SR (k/10) | Время | Поведение |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `box_target_4` | `env_cfg.reward_config.scales.box_target = 4.0` | `python3 -u train.py --exp_name default4096/box_target_4 --box_target 4` | 959.24 | 10/10 | 58 мин 53 с | Поднял и доставил куб во всех 10 эпизодах |

По награде ожидание сбылось (-454.90), а по SR нет: у baseline 10/10, у box_target_4 те же 10/10.

## Оценка со штатными весами награды

Средняя награда за эпизод в `inference.py` со стандартными весами среды (10 эпизодов, seed 42-51).

| Запуск | Чекпоинт | Средняя награда за эпизод | Подъемы | Медиана до цели |
| --- | --- | ---: | ---: | ---: |
| `baseline` | `model_1000.pt` | 1513.59 | 10/10 | 0.65 см |
| `scale_500` | `model_499.pt` | 1336.25 | 10/10 | 3.29 см |
| `box_target_40` | `model_1000.pt` | 691.89 | 0/10 | 38.52 см |
| `qpos_30` | `model_1000.pt` | 106.83 | 0/10 | 38.52 см |
| `box_target_4` | `model_1000.pt` | 1479.19 | 10/10 | 0.84 см |

![Награда по итерациям PPO](learning.png)

Кривые сглажены по 20 последним итерациям, вертикальные шкалы разные (начальные итерации без завершенных эпизодов в CSV не попали).

Файлы: [summary.csv](summary.csv), [episodes.csv](episodes.csv), [learning.csv](learning.csv).
