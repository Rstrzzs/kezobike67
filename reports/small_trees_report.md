# Экспериментальный вариант с улучшенной кросс-валидацией

Опубликован по просьбе пользователя для проверки на Kaggle. Оценка соревнования пока неизвестна.

| Проверка | Предыдущий вариант | Экспериментальный вариант |
| --- | ---: | ---: |
| OOF MAE, те же три фолда | 80.0778 | 79.5366 |
| MAE на тех же 62 отложенных днях | 76.8549 | 77.4673 |

Новые фолды — 77.2732, 81.8859, 79.4383. На отложенных днях модель оказалась хуже, поэтому она обозначена как экспериментальная.

Состав — 62.5% power_pipeline и 37.5% LightGBM с 15 листьями и случайными порогами, обученного на квадратном корне цели. Выбор числа деревьев использует MAE на исходной шкале. Лимит поиска 20000, выбранная медиана остановок 13569. Проверены девять весов с шагом 0.125. Погодные признаки и известный погодный справочник совпадают с предыдущими версиями, описанными в context_report.md. Для нового периода нужен его почасовой прогноз погоды.

Holdout ранее уже использовался и публиковался в проекте. OOF участвовала в подборе, поэтому её оценка может быть оптимистичной. Все строки валидации сохранены, фолды разделены по целым дням.

Модель — models/small_trees_pipeline.joblib, CSV — submissions/submission_small_trees.csv. Формат и все 1320 строк проверены. Отдельный процесс CLI воспроизвёл CSV, проверены одиночные прогнозы и нулевой прогноз для закрытого проката.

Для воспроизведения используйте исходные CSV организаторов и requirements.txt. Из корня репозитория выполните команды.

    python -m src.improve
    python -m src.refine --search
    python -m src.refine
    python -m src.calibration --search
    python -m src.calibration
    python -m src.power --search
    python -m src.power
    python -m src.small_trees --search
    python -m src.small_trees
    python -m src.infer --model models/small_trees_pipeline.joblib --input data/test.csv --template data/sample_submission.csv --output submissions/submission_small_trees.csv

Параметры находятся в configs/small_trees.json, измерения в reports/small_trees_validation.json.
