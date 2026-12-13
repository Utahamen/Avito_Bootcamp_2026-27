# Исследовательский журнал

## screen-volume

Увеличение объёма train меняет качество и рейтинг моделей.

72 обучения на F0. Фолды A и B, вложенные 30%, 50%, 75%, 100%, у бустинга 80 итераций, у логистической регрессии 70.

**Решение** — pending

Комментарий пользователя отсутствует.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| cat_yeti | A+B | 0.284799 |
| cat_yeti | A+B | 0.282094 |
| logistic | A+B | 0.281066 |
| logistic | A+B | 0.280948 |
| logistic | A+B | 0.280098 |
| logistic | A+B | 0.279878 |
| cat_yeti | A+B | 0.279859 |
| cat_yeti | A+B | 0.278461 |
| cat_reg | A+B | 0.276746 |
| cat_reg | A+B | 0.276579 |
| cat_multi | A+B | 0.276199 |
| cat_reg | A+B | 0.274073 |
| cat_multi | A+B | 0.273120 |
| cat_multi | A+B | 0.272789 |
| lgb_reg | A+B | 0.271979 |
| cat_multi | A+B | 0.271471 |
| cat_reg | A+B | 0.269873 |
| lgb_reg | A+B | 0.269869 |
| lgb_multi | A+B | 0.266285 |
| lgb_xendcg | A+B | 0.262886 |
| lgb_reg | A+B | 0.261761 |
| lgb_xendcg | A+B | 0.261501 |
| lgb_multi | A+B | 0.261495 |
| lgb_reg | A+B | 0.260489 |
| lgb_multi | A+B | 0.256837 |
| lgb_lambda | A+B | 0.256012 |
| lgb_xendcg | A+B | 0.255787 |
| lgb_multi | A+B | 0.255444 |
| lgb_lambda | A+B | 0.253678 |
| xgb_ndcg | A+B | 0.253601 |
| lgb_lambda | A+B | 0.251649 |
| lgb_xendcg | A+B | 0.250157 |
| lgb_lambda | A+B | 0.247123 |
| xgb_ndcg | A+B | 0.245074 |
| xgb_ndcg | A+B | 0.243793 |
| xgb_ndcg | A+B | 0.236448 |

Записей MLflow — 72. Подробности и конфигурации в JSON.

## screen-duration

Больший бюджет обучения может повысить NDCG@10 некоторых моделей.

18 запусков на F0 и полном train фолдов A и B. Внутренний Early Stopping и переобучение. Для L-BFGS проверена сходимость.

**Решение** — pending

Комментарий пользователя отсутствует.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| cat_yeti | A+B | 0.283235 |
| logistic | A+B | 0.280285 |
| cat_multi | A+B | 0.279041 |
| cat_reg | A+B | 0.277674 |
| lgb_reg | A+B | 0.271746 |
| lgb_multi | A+B | 0.269198 |
| lgb_xendcg | A+B | 0.264904 |
| lgb_lambda | A+B | 0.258840 |
| xgb_ndcg | A+B | 0.252380 |

Записей MLflow — 18. Подробности и конфигурации в JSON.

## fe-cat-rankers

Эффект новых групп признаков различается у YetiRank и CatBoostClassifier.

Фолды A и B, seed 42, полный train. Сравнение с F0 на одинаковых выдачах. Исследование завершено. Общая оценка A+B составила 0.297849 для CatBoostClassifier и 0.297609 для YetiRank.

**Решение** — pending

Комментарий пользователя отсутствует.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| cat_multi | A+B | 0.297849 |
| cat_yeti | A+B | 0.297609 |

Записей MLflow — 4. Подробности и конфигурации в JSON.

## fe-f1

Относительное положение объявления в выдаче меняет NDCG@10.

Фолды A и B, seed 42, полный train. Сравнение с F0 на одинаковых выдачах.

**Решение** — accepted



- 2026-12-11T18:34:11.456659+03:00 · accepted · Прирост на деревьях. Для LR отдельно почти нейтральна, полезна в сочетании с F5.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| cat_reg | A+B | 0.285093 |
| logistic | A+B | 0.280378 |
| lgb_reg | A+B | 0.276008 |

Записей MLflow — 6. Подробности и конфигурации в JSON.

## fe-f5

Классическая текстовая релевантность добавляет сигнал к F0.

Фолды A и B, seed 42, полный train. Сравнение с F0 на одинаковых выдачах.

**Решение** — accepted



- 2026-12-11T18:34:11.642321+03:00 · accepted · Классический NLP улучшил все три модели относительно F0.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| cat_reg | A+B | 0.285601 |
| logistic | A+B | 0.283083 |
| lgb_reg | A+B | 0.281290 |

Записей MLflow — 6. Подробности и конфигурации в JSON.

## fe-f1-f5

Относительные и текстовые признаки дополняют друг друга.

Фолды A и B, seed 42, полный train. Сравнение с F0 на одинаковых выдачах.

**Решение** — accepted



- 2026-12-11T18:34:11.827058+03:00 · accepted · Совместное использование F1 и F5 улучшило качество всех моделей.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| cat_reg | A+B | 0.292742 |
| logistic | A+B | 0.288316 |
| lgb_reg | A+B | 0.281748 |

Записей MLflow — 6. Подробности и конфигурации в JSON.

## fe-f1-f5-f7

Относительная текстовая релевантность внутри выдачи добавляет сигнал к F0, F1 и F5.

Фолды A и B, seed 42, полный train. Сравнение с F0 на одинаковых выдачах.

**Решение** — accepted



- 2026-12-11T18:34:15.989364+03:00 · accepted · F7 улучшила все три модели на обоих фолдах. Лучший NDCG 0.296273 у CatBoostRegressor.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| cat_reg | A+B | 0.296273 |
| logistic | A+B | 0.290790 |
| lgb_reg | A+B | 0.285510 |

Записей MLflow — 6. Подробности и конфигурации в JSON.

## fe-f2

Нелинейные преобразования, взаимодействия и специальные значения добавляют сигнал к F0+F1+F5+F7.

Фолды A и B, seed 42, полный train. Сравнение с базовым набором и парный bootstrap.

**Решение** — pending



- 2026-12-11T20:17:19.419197+03:00 · pending · Наблюдается небольшой прирост регрессионных моделей. Независимая статистическая значимость F2 не установлена.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| cat_reg | A+B | 0.296933 |
| lgb_reg | A+B | 0.287521 |

Записей MLflow — 4. Подробности и конфигурации в JSON.

## fe-f3

Концентрация, давность и соответствие персональной цене добавляют сигнал к F0+F1+F5+F7.

Фолды A и B, seed 42, полный train. Сравнение с базовым набором и парный bootstrap.

**Решение** — accepted



- 2026-12-11T20:17:19.613179+03:00 · accepted · LightGBM: delta=0.003615, CI95=[0.000832,0.006316]. Положительный эффект на обоих фолдах.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| cat_reg | A+B | 0.297243 |
| lgb_reg | A+B | 0.289125 |

Записей MLflow — 4. Подробности и конфигурации в JSON.

## fe-f2-f3

F2 и F3 вместе меняют качество относительно каждого отдельного блока.

Фолды A и B, seed 42, полный train. Сравнение с базовым набором и парный bootstrap.

**Решение** — pending



- 2026-12-11T20:17:19.806673+03:00 · pending · CatBoostRegressor: delta=0.001031, CI95=[-0.001497,0.003349]. Полный набор сохранён по наблюдаемой метрике.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| cat_reg | A+B | 0.297304 |
| lgb_reg | A+B | 0.288724 |

Записей MLflow — 4. Подробности и конфигурации в JSON.

## fe-f2-f3-finalists

Нелинейные и персональные признаки меняют NDCG@10.

Временная валидация на фолдах из конфигурации.

**Решение** — accepted



- 2026-12-11T20:17:20.695529+03:00 · accepted · LR: значимый прирост на A и B, combined delta=0.004023. CBC: положительный, но незначимый эффект. YetiRank: значимый эффект не обнаружен.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| cat_multi | A+B | 0.298866 |
| cat_yeti | A+B | 0.297208 |
| logistic | A+B | 0.294813 |

Записей MLflow — 6. Подробности и конфигурации в JSON.

## ENS-01

Разнообразие рангов и ошибок оставляет возможности для ансамбля.

Сохранённые прогнозы фолдов A и B. Официальная NDCG@10 и оценка переноса.

**Решение** — pending

Комментарий пользователя отсутствует.

Записей MLflow — 0. Подробности и конфигурации в JSON.

## ENS-02

Нормализация внутри выдачи меняет качество ансамбля равных весов.

Сохранённые прогнозы фолдов A и B. Официальная NDCG@10 и оценка переноса.

**Решение** — pending

Комментарий пользователя отсутствует.

Записей MLflow — 0. Подробности и конфигурации в JSON.

## ENS-03

Отдельные пары улучшают перенос A → B.

Сохранённые прогнозы фолдов A и B. Официальная NDCG@10 и оценка переноса.

**Решение** — pending

Комментарий пользователя отсутствует.

Записей MLflow — 0. Подробности и конфигурации в JSON.

## ENS-04

Поиск с ограниченным числом активных моделей улучшает результат относительно пар.

Сохранённые прогнозы фолдов A и B. Официальная NDCG@10 и оценка переноса.

**Решение** — pending

Комментарий пользователя отсутствует.

Записей MLflow — 0. Подробности и конфигурации в JSON.

## ENS-05

Веса и способы объединения переносятся между временными фолдами.

Сохранённые прогнозы фолдов A и B. Официальная NDCG@10 и оценка переноса.

**Решение** — pending

Комментарий пользователя отсутствует.

Записей MLflow — 0. Подробности и конфигурации в JSON.

## ENS-06

Варианты веса контакта 3 и 7 дают различный вклад в ансамбль.

Сохранённые прогнозы фолдов A и B. Официальная NDCG@10 и оценка переноса.

**Решение** — pending

Комментарий пользователя отсутствует.

Записей MLflow — 0. Подробности и конфигурации в JSON.

## EXP-DRIFT-01

Изменения полноты истории, текстовой релевантности и состава выдач связаны с устойчивостью NDCG во времени.

Размеченные дни 0–4, PSI/KS/Вассерштейн и JS, adversarial validation по целым выдачам и сегментная проверка фиксированных ансамблей.

**Решение** — pending



- 2026-12-12T22:21:49+03:00 · pending · Smoke проверил все стадии, включая повторную оценку сохранённых моделей по сегментам. На контрольном дне Transfer недоступен из-за отсутствующих прогнозов двух компонент. Гипотезы абляции, маскирования истории и адаптации перечислены в DRIFT.md. Выводы о направлении сдвига отложены до полноразмерного запуска.

Записей MLflow — 1. Подробности и конфигурации в JSON.

## EXP-DRIFT-01-FIX

Контрольные метрики можно восстановить по проверенным прогнозам RELEASE-02.

Ranking-only, HistoricalControl и сверка сегментов дня 4 с RELEASE-02.

**Решение** — accepted



- 2026-12-12T23:09:33+03:00 · accepted · Сравнены 6 397 выдач с действием. Все четыре контрольные метрики совпали с RELEASE-02. В полном adversarial validation 10 из 15 моделей Logistic Regression упёрлись в лимит 500 итераций. Этап adversarial validation повторно не запускался.

Записей MLflow — 2. Подробности и конфигурации в JSON.

## EXP-ROBUST-01

Ранги и z-score pCTR устойчивее абсолютного pCTR и могут улучшить временной перенос.

Фолды A/B, 30% целых выдач, фиксированные параметры и парный bootstrap.

**Решение** — pending



- 2026-12-12T23:09:33+03:00 · pending · Пройдены 16 smoke-обучений. Полные исходные бюджеты и 30%-ная матрица ожидают локального запуска. Проверка 100%, контроль и stress-test принимают явно выбранные варианты.

Записей MLflow — 1. Подробности и конфигурации в JSON.

## EXP-OPT-01

Подбор параметров CatBoost на фиксированных признаках улучшит временную NDCG@10.

Optuna TPE и Experiment Runner. Независимые SQLite studies по моделям и стадиям, baseline в каждой доле, целевая метрика взвешена по числу положительных выдач A/B.

**Решение** — pending



- 2026-12-13T01:04:36+03:00 · pending · Smoke завершил четыре trials и восемь фолдов. Метрики по выдачам сверены с официальной NDCG@10, возобновление не потребовало новых обучений. Исторический YetiRank использует l2_leaf_reg около нуля; в новых trials L2 ограничен диапазоном 1–30. Полноразмерный подбор, promotion и confirm ожидают локального запуска.

Записей MLflow — 4. Подробности и конфигурации в JSON.

## EXP-GPU-01

CatBoost GPU ускоряет fit на тех же временных фолдах.

Парное сравнение с EXP-OPT-01 CPU при 30% обучения и полной валидации A/B.

**Решение** — accepted



- 2026-12-13T02:35:23+03:00 · accepted · Проверены 12 фолдов фиксированного 30%-ного бенчмарка с сохранёнными CPU trials. Когорты train и validation совпали. GPU подтверждён параметрами модели и измерениями NVIDIA. Повтор YetiRank, доверительные интервалы и данные производительности сохранены. Массовый поиск и проверка 100% данных не запускались.

Записей MLflow — 6. Подробности и конфигурации в JSON.

## EXP-ENS-03

Фиксированный RRF по оптимизированным CPU/GPU-компонентам меняет качество относительно исторического Pairs.

Четыре заранее заданные пары. RRF k=10 и веса 0.5/0.5. Размеченные A/B и контрольный день 4 по сохранённым прогнозам.

**Решение** — inconclusive



- 2026-12-13T05:24:44+03:00 · inconclusive · GPU Best-Best получил 0.300546358 на A+B и 0.299811393 на дне 4. Смешанный CPU Classifier + GPU YetiRank получил 0.300280816 на дне 4, но уступил CPU Pairs на A/B. Интервалы всех сравнений с Pairs включают ноль. Два YAML подготовлены. Финальная подгонка, копирование test и отправка не выполнялись.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| cpu-pairs | A+B | 0.300076 |
| cpu-pairs | control | 0.299335 |
| gpu-best-best | A+B | 0.300546 |
| gpu-best-best | control | 0.299811 |
| cpu-classifier-gpu-yeti | A+B | 0.299122 |
| cpu-classifier-gpu-yeti | control | 0.300281 |
| gpu-classifier-cpu-yeti | A+B | 0.299674 |
| gpu-classifier-cpu-yeti | control | 0.299774 |

Записей MLflow — 6. Подробности и конфигурации в JSON.

## EXP-F4-F6-NLP

Частоты истории, семантика запроса и заголовка и дополнительные лексические признаки могут улучшить временное ранжирование.

Целые выдачи, seed 42, train 30%, A/B, фиксированные GPU-параметры. Для F4 сравнение только на B.

**Решение** — accepted



- 2026-12-13T13:24:53+03:00 · inconclusive · F4 ухудшил точечные оценки на B. NLP_EXTRA по отдельности снизил A+B обеих моделей. Оба E5 дали разведочный прирост на 30%, широкий парный интервал пока ограничивает выводы. В момент смены режима остановлен cross-encoder. Полноценные следующие серии запускает пользователь. Официальная submission-04 — GPU Best-Best, 0.29746015, 10466 выдач.

- 2026-12-13T15:56:46.879704+03:00 · accepted · F4 rejected. NLP_EXTRA alone rejected. Both E5-base: Confirm A+B=0.301395122; Control=0.302319322; Stepik submission-05=0.29780974, 10466 evaluated searches. New best.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| base_cat_yeti | A+B | 0.297738 |
| lexical_cat_multi | A+B | 0.297928 |
| lexical_cat_yeti | A+B | 0.295495 |
| small_cat_multi | A+B | 0.300190 |
| best-best | A+B | 0.298909 |
| add0.5_base_cat_multi | A+B | 0.300355 |
| both_small | A+B | 0.300067 |
| freq_cat_multi | B | 0.292454 |
| freq_cat_yeti | B | 0.292519 |
| history_cat_multi | B | 0.293715 |
| history_cat_yeti | B | 0.292492 |
| both_base | Confirm A+B | 0.301395 |
| both_base | Control | 0.302319 |

Записей MLflow — 21. Подробности и конфигурации в JSON.

## EXP-LTR-02

Seed-ансамбли и альтернативные функции потерь могут повысить качество ранжирования.

Целые выдачи, seed выборки 42, GPU. Seed 42/123/2026 на 100% A/B; QuerySoftMax RAW/IDCG и PairLogit на 30% A/B. Три seed-ансамбля зафиксированы до Control (день 4 ранее использовался).

**Решение** — inconclusive



- 2026-12-13T18:02:13.928944+03:00 · inconclusive · QuerySoftMax RAW/IDCG и PairLogit отклонены при проверенных гиперпараметрах. Seed Ensemble Classifier улучшил A+B (0.302066995337) и Control (0.303236590055), но Stepik submission-06 = 0.29733271 (10466 выдач), ниже submission-05 = 0.29780974. Лучший релиз не изменился. Локальные доверительные интервалы прироста включают ноль.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| add-25-pairlogit | Screening 30% A+B | 0.297166 |
| add-25-qsm-idcg | Screening 30% A+B | 0.299335 |
| add-25-qsm-raw | Screening 30% A+B | 0.299231 |
| add-50-pairlogit | Screening 30% A+B | 0.287663 |
| add-50-qsm-idcg | Screening 30% A+B | 0.297335 |
| add-50-qsm-raw | Screening 30% A+B | 0.296270 |
| both-base | Screening 30% A+B | 0.299879 |
| classifier-s42 | Screening 30% A+B | 0.299607 |
| pairlogit | Screening 30% A+B | 0.258560 |
| qsm-idcg | Screening 30% A+B | 0.288402 |
| qsm-raw | Screening 30% A+B | 0.286201 |
| replace-yeti-pairlogit | Screening 30% A+B | 0.288551 |
| replace-yeti-qsm-idcg | Screening 30% A+B | 0.297379 |
| replace-yeti-qsm-raw | Screening 30% A+B | 0.296215 |
| yeti-s42 | Screening 30% A+B | 0.297738 |
| both-base | Confirm 100% A+B | 0.301395 |
| both-seeds | Confirm 100% A+B | 0.301921 |
| classifier-s123 | Confirm 100% A+B | 0.300819 |
| classifier-s2026 | Confirm 100% A+B | 0.300640 |
| classifier-s42 | Confirm 100% A+B | 0.301051 |
| classifier-seeds | Confirm 100% A+B | 0.301450 |
| replace-classifier-seeds | Confirm 100% A+B | 0.302067 |
| replace-yeti-seeds | Confirm 100% A+B | 0.301609 |
| yeti-s123 | Confirm 100% A+B | 0.301057 |
| yeti-s2026 | Confirm 100% A+B | 0.301029 |
| yeti-s42 | Confirm 100% A+B | 0.300194 |
| yeti-seeds | Confirm 100% A+B | 0.300890 |
| both-base | Control 100% | 0.302319 |
| both-seeds | Control 100% | 0.302970 |
| classifier-s42 | Control 100% | 0.301325 |
| replace-classifier-seeds | Control 100% | 0.303237 |
| replace-yeti-seeds | Control 100% | 0.302547 |
| yeti-s42 | Control 100% | 0.300824 |

Записей MLflow — 18. Подробности и конфигурации в JSON.

## EXP-LTR-03

Разнородные модели и коррекция pCTR улучшают ансамбль ранжирования.

Residual CatBoost RMSE, RankNet, Neural LambdaRank, Top-One ListNet; A/B 30/50/100%, замороженный Control 100%; RRF k=10.

**Решение** — inconclusive



- 2026-12-13T19:12:34.930991+03:00 · inconclusive · RankNet и ListNet отложены после Screening. Residual и Neural LambdaRank улучшили ансамбли на Promotion и Confirm, но четыре замороженных кандидата уступили Both E5-base на Control. Лучший новый A+B: add-10-lambdarank 0.302116954502; лучший новый Control: add-20-lambdarank 0.301878365840 против 0.302319321517. Интервалы Control включают ноль. Сохраняем прогнозы для EXP-LTR-04; новая конкурсная отправка не выполнена, submission-05 остаётся лучшей.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| both-base | A+B 30% | 0.299879 |
| lambdarank | A+B 30% | 0.285011 |
| add-10-lambdarank | A+B 30% | 0.300550 |
| add-20-lambdarank | A+B 30% | 0.300393 |
| add-30-lambdarank | A+B 30% | 0.299052 |
| replace-classifier-lambdarank | A+B 30% | 0.295761 |
| replace-yeti-lambdarank | A+B 30% | 0.295642 |
| listnet | A+B 30% | 0.269618 |
| add-10-listnet | A+B 30% | 0.299901 |
| add-20-listnet | A+B 30% | 0.299704 |
| add-30-listnet | A+B 30% | 0.299076 |
| replace-classifier-listnet | A+B 30% | 0.289884 |
| replace-yeti-listnet | A+B 30% | 0.291808 |
| ranknet | A+B 30% | 0.283451 |
| add-10-ranknet | A+B 30% | 0.299857 |
| add-20-ranknet | A+B 30% | 0.299960 |
| add-30-ranknet | A+B 30% | 0.300019 |
| replace-classifier-ranknet | A+B 30% | 0.296526 |
| replace-yeti-ranknet | A+B 30% | 0.296407 |
| residual | A+B 30% | 0.291318 |
| add-10-residual | A+B 30% | 0.299493 |
| add-20-residual | A+B 30% | 0.299809 |
| add-30-residual | A+B 30% | 0.299560 |
| replace-classifier-residual | A+B 30% | 0.298061 |
| replace-yeti-residual | A+B 30% | 0.298050 |
| both-base | A+B 50% | 0.300582 |
| lambdarank | A+B 50% | 0.286953 |
| add-10-lambdarank | A+B 50% | 0.301347 |
| add-20-lambdarank | A+B 50% | 0.302085 |
| add-30-lambdarank | A+B 50% | 0.301421 |
| replace-classifier-lambdarank | A+B 50% | 0.296508 |
| replace-yeti-lambdarank | A+B 50% | 0.298269 |
| residual | A+B 50% | 0.296723 |
| add-10-residual | A+B 50% | 0.301596 |
| add-20-residual | A+B 50% | 0.301586 |
| add-30-residual | A+B 50% | 0.301577 |
| replace-classifier-residual | A+B 50% | 0.300846 |
| replace-yeti-residual | A+B 50% | 0.300616 |
| both-base | A+B 100% | 0.301395 |
| lambdarank | A+B 100% | 0.291542 |
| add-10-lambdarank | A+B 100% | 0.302117 |
| add-20-lambdarank | A+B 100% | 0.301730 |
| add-30-lambdarank | A+B 100% | 0.300884 |
| replace-classifier-lambdarank | A+B 100% | 0.299363 |
| replace-yeti-lambdarank | A+B 100% | 0.299640 |
| residual | A+B 100% | 0.296734 |
| add-10-residual | A+B 100% | 0.301818 |
| add-20-residual | A+B 100% | 0.301792 |
| add-30-residual | A+B 100% | 0.301858 |
| replace-classifier-residual | A+B 100% | 0.299974 |
| replace-yeti-residual | A+B 100% | 0.300588 |
| gpu-best-best | A+B 100% | 0.300546 |
| swap-gpu-classifier | A+B 100% | 0.301349 |
| swap-gpu-yeti | A+B 100% | 0.301105 |
| seed-classifier | A+B 100% | 0.301450 |
| seed-classifier-plus-yeti | A+B 100% | 0.302067 |
| seed-classifier-plus-gpu-yeti | A+B 100% | 0.301213 |
| both-base | Control 100% | 0.302319 |
| gpu-best-best | Control 100% | 0.299811 |
| swap-gpu-classifier | Control 100% | 0.301267 |
| swap-gpu-yeti | Control 100% | 0.301011 |
| seed-classifier | Control 100% | 0.301862 |
| seed-classifier-plus-yeti | Control 100% | 0.303237 |
| seed-classifier-plus-gpu-yeti | Control 100% | 0.301725 |
| add-10-lambdarank | Control 100% | 0.301777 |
| add-20-lambdarank | Control 100% | 0.301878 |
| add-10-residual | Control 100% | 0.301639 |
| add-30-residual | Control 100% | 0.301129 |

Записей MLflow — 18. Подробности и конфигурации в JSON.

## EXP-LTR-04

Разнородные модели, альтернативная агрегация и абляция локации улучшают временную устойчивость ранжирования.

41 ансамбль по архивным прогнозам A/B 100%; 6 screening-fit XENDCG Wide/Compact и CatBoost без location_id на 30%; три замороженных ансамбля Control без новых fit.

**Решение** — inconclusive



- 2026-12-13T19:46:01.014668+03:00 · inconclusive · XENDCG и абляция не продвинуты. Медиана 4 моделей лидирует на A+B (0.302459957637), но Control 0.301121675103 ниже Both E5-base (0.302319321517). Совместный RRF 40/40/10/10: A+B 0.302328817532, Control 0.301940321707. Percentile Rank: A+B 0.301655339243, Control 0.301992980272. Все интервалы прироста Control включают ноль. Совместный RRF — исследовательский кандидат для последней попытки, если сохраняется лучший результат; превосходство не доказано. Submission-05 остаётся лучшей по Stepik; новой отправки ещё нет. Стекинг отложен.

| Модель | Фолды | NDCG@10 |
|---|---|---:|
| both-base | A+B 100% | 0.301395 |
| both-rrf5 | A+B 100% | 0.301499 |
| both-rrf20 | A+B 100% | 0.301255 |
| both-rrf60 | A+B 100% | 0.301262 |
| both-percentile | A+B 100% | 0.301655 |
| both-zscore | A+B 100% | 0.301662 |
| both-zclip | A+B 100% | 0.301449 |
| residual | A+B 100% | 0.296734 |
| add-10-residual | A+B 100% | 0.301818 |
| add-20-residual | A+B 100% | 0.301792 |
| add-30-residual | A+B 100% | 0.301858 |
| lambdarank | A+B 100% | 0.291542 |
| add-10-lambdarank | A+B 100% | 0.302117 |
| add-20-lambdarank | A+B 100% | 0.301730 |
| add-30-lambdarank | A+B 100% | 0.300884 |
| joint-1-rrf5 | A+B 100% | 0.302277 |
| joint-1-rrf10 | A+B 100% | 0.302329 |
| joint-1-rrf20 | A+B 100% | 0.302248 |
| joint-2-rrf5 | A+B 100% | 0.302254 |
| joint-2-rrf10 | A+B 100% | 0.302034 |
| joint-2-rrf20 | A+B 100% | 0.301791 |
| joint-3-rrf5 | A+B 100% | 0.302184 |
| joint-3-rrf10 | A+B 100% | 0.301948 |
| joint-3-rrf20 | A+B 100% | 0.301892 |
| joint-4-rrf5 | A+B 100% | 0.301905 |
| joint-4-rrf10 | A+B 100% | 0.302110 |
| joint-4-rrf20 | A+B 100% | 0.302072 |
| joint-1-percentile | A+B 100% | 0.301914 |
| joint-1-zclip | A+B 100% | 0.302247 |
| median-residual-lambdarank | A+B 100% | 0.302460 |
| median-residual | A+B 100% | 0.301740 |
| median-lambdarank | A+B 100% | 0.301966 |
| gpu-best-best | A+B 100% | 0.300546 |
| gpu-classifier-e5-yeti | A+B 100% | 0.301349 |
| e5-classifier-gpu-yeti | A+B 100% | 0.301105 |
| seed-classifier | A+B 100% | 0.301450 |
| seed-plus-yeti-rrf10 | A+B 100% | 0.302067 |
| seed-plus-yeti-rrf20 | A+B 100% | 0.301993 |
| seed-plus-yeti-percentile | A+B 100% | 0.301787 |
| seed-plus-yeti-zclip | A+B 100% | 0.301736 |
| seed-joint-rrf10 | A+B 100% | 0.302210 |
| both-base | A+B 30% | 0.299879 |
| both-rrf5 | A+B 30% | 0.299889 |
| both-rrf20 | A+B 30% | 0.299866 |
| both-rrf60 | A+B 30% | 0.299674 |
| both-percentile | A+B 30% | 0.299721 |
| both-zscore | A+B 30% | 0.300251 |
| both-zclip | A+B 30% | 0.299919 |
| xendcg-wide | A+B 30% | 0.251886 |
| add-10-xendcg-wide | A+B 30% | 0.299494 |
| add-20-xendcg-wide | A+B 30% | 0.298505 |
| add-30-xendcg-wide | A+B 30% | 0.296091 |
| xendcg-compact | A+B 30% | 0.251416 |
| add-10-xendcg-compact | A+B 30% | 0.299419 |
| add-20-xendcg-compact | A+B 30% | 0.297990 |
| add-30-xendcg-compact | A+B 30% | 0.294930 |
| classifier-no-location | A+B 30% | 0.298702 |
| replace-no-location | A+B 30% | 0.298935 |
| both-base | Control 100% | 0.302319 |
| median-residual-lambdarank | Control 100% | 0.301122 |
| joint-1-rrf10 | Control 100% | 0.301940 |
| both-percentile | Control 100% | 0.301993 |

Записей MLflow — 6. Подробности и конфигурации в JSON.

## EXP-CLEANUP-01

Фактические семь попыток перечислены в experiments/stepik_attempts.csv. Попытки 5 и 6 получили 0.29780974. Вероятно, шестая повторяет Both E5-base, совпадение файлов не подтверждено. Внутренний submission-06 (Seed Ensemble) соответствует попытке Stepik 7. Joint RRF обучен, проверен и упакован в release-candidate-07 (8db2d13). Конкурсной метрики у него нет.

Лучший конкурсный релиз — best-submission-05, 490ec8b7180ef732caa6720ce799f33ae2800c4f. Таблица внутренних релизов сохранена в прежнем виде.
