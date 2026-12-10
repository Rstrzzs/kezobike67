# Экспериментальная смесь с HistGradientBoosting

Цель пользователя — приблизиться к MAE 73 на Kaggle. Оценка нового submission_histogram.csv пока неизвестна. Подтверждённый пользователем результат submission_power.csv — 75.32567. Экспериментальный submission_small_trees.csv пользователь ещё не отправлял.

| Проверка | Power | Small trees | Новый вариант |
| --- | ---: | ---: | ---: |
| OOF MAE, те же три фолда | 80.0778 | 79.5366 | 79.3751 |
| MAE на тех же 62 отложенных днях | 76.8549 | 77.4673 | 76.6684 |

Улучшение на отложенных днях относительно подтверждённой модели Power небольшое. Новые фолды — 77.2013, 81.7260, 79.1841.

Рассмотрены десять конфигураций на первом development-фолде: HistGradientBoosting с абсолютной и квадратичной ошибками, разными масштабами цели и числом листьев, XGBoost через штатный интерфейс с абсолютной и квадратичной ошибками и глубинами 3–7. XGBoost не дал полезного выигрыша в проверенных смесях. Два варианта HistGradientBoosting с квадратичной ошибкой для квадратного корня цели проверены на всех трёх прежних фолдах.

Выбран состав 87.5% экспериментальной модели Small trees, 6.25% HistGradientBoosting с 15 листьями и 1000 деревьев, 6.25% HistGradientBoosting с 31 листом и 600 деревьев. Использованы 153 комбинации весов с шагом 0.0625. Число деревьев — медиана лучших остановок по трём фолдам, MAE измерялась на исходной шкале каждые 100 итераций. Веса зафиксированы до итоговой отложенной проверки.

Новые модели используют прежний погодный контекст, известный из файлов организаторов. Код пропусков -999 преобразуется в NaN и при обучении, и при прогнозировании. Предсказанный корень цели обрезается до нуля и возводится в квадрат до усреднения. Закрытый прокат получает нулевой прогноз.

Holdout ранее уже использовался и публиковался в проекте. Это повторная проверка, а OOF после подбора может быть оптимистична. Оценка 73 на скрытом тесте Kaggle не заявляется. Для другого периода требуется обновление почасового погодного справочника, описанного в context_report.md. Веб-интерфейс использует прежний pipeline.

## Воспроизведение

Используйте исходные файлы организаторов в data/ и requirements.txt. Из корня репозитория выполните команды.

    python -m src.improve
    python -m src.refine --search
    python -m src.refine
    python -m src.calibration --search
    python -m src.calibration
    python -m src.power --search
    python -m src.power
    python -m src.small_trees --search
    python -m src.small_trees
    python -m src.histogram --search
    python -m src.histogram
    python -m src.infer --model models/histogram_pipeline.joblib --input data/test.csv --template data/sample_submission.csv --output submissions/submission_histogram.csv
    python -m pytest -q

Параметры находятся в configs/histogram.json, модель в models/histogram_pipeline.joblib, измерения в reports/histogram_validation.json. Тесты проверяют обработку пропусков и загрузку модели в отдельном процессе CLI.
