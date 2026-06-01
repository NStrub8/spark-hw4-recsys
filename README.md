# Домашнее задание 4. Рекомендательные системы и Spark MLlib

Решение [BigData_HW4](https://github.com/SergUSProject/IntelligentSystemsAndTechnologies/blob/main/HomeWork/spark/docs/BigData_HW4.md)
на датасете MovieLens с помощью PySpark (DataFrame API + MLlib).

## Вариант
| Задание | Вариант | Содержание |
|---|---|---|
| 1. Анализ датасета | 1 | Animation, Romance, Documentary |
| 2. Коллаборативная фильтрация | 2 | по схожести **объектов** (item-based) |
| 3. Факторизация матрицы | — | ALS + кросс-валидация k-folds (k=4) |

## Файлы
- `hw4_solution.ipynb` — основной ноутбук с решением и результатами
- `hw4_solution.html` — тот же ноутбук в HTML
- `hw4_solution.py` — скрипт-версия: `python hw4_solution.py ml-latest-small`
- `build_notebook.py` — генератор ноутбука

## Запуск
```bash
# 1. Скачать данные (небольшой набор)
curl -L -o ml-latest-small.zip https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip ml-latest-small.zip

# 2. Запустить
python hw4_solution.py ml-latest-small
# либо открыть hw4_solution.ipynb в Jupyter
```
Для полного набора: скачать `ml-latest.zip` и указать `DATA_PATH="ml-latest"`.

## Результаты (ml-latest-small), RMSE на тесте
| Подход | RMSE |
|---|---|
| Базовый (предсказание среднего) | 1.0504 |
| Item-based коллаборативная фильтрация | 0.8796 |
| ALS (rank=15, regParam=0.1) | 0.8768 |

**Вывод:** факторизация матрицы (ALS) даёт меньший RMSE, чем item-based CF; обе модели заметно точнее базовой.
