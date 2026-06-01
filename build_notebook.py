"""Генерация Jupyter-ноутбука hw4_solution.ipynb из готовых ячеек."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# ДОМАШНЕЕ ЗАДАНИЕ 4. Рекомендательные системы и Spark MLlib

**Вариант:**
* **Задание 1 → Вариант 1:** Animation, Romance, Documentary
* **Задание 2 → Вариант 2:** коллаборативная фильтрация по схожести **объектов** (item-based)
* **Задание 3:** факторизация матрицы ALS + кросс-валидация k-folds (k=4)

**Датасет MovieLens:** сначала небольшой (`ml-latest-small`), затем полный (`ml-latest`).
Чтобы прогнать полный набор — поменяйте `DATA_PATH` и перезапустите ноутбук.""")

code('''import math
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

# Параметры запуска
DATA_PATH      = "ml-latest-small"   # или "ml-latest" для полного набора
SEED           = 42
VARIANT_GENRES = ["Animation", "Romance", "Documentary"]  # Задание 1, вариант 1
TOPK_NEIGHBORS = 30                  # число соседей для item-based CF
MIN_RATINGS    = 10                  # порог "больше 10 рейтингов"

spark = (
    SparkSession.builder
    .appName("HW4_RecSys")
    .config("spark.sql.shuffle.partitions", "16")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")''')

code('''movies = spark.read.csv(f"{DATA_PATH}/movies.csv", header=True, inferSchema=True)
ratings = (
    spark.read.csv(f"{DATA_PATH}/ratings.csv", header=True, inferSchema=True)
    .select("userId", "movieId", "rating")
)

print(f"Датасет: {DATA_PATH}")
print(f"Фильмов:   {movies.count()}")
print(f"Рейтингов: {ratings.count()}")
movies.show(5, truncate=False)
ratings.show(5)''')

# ---- Task 1 ----
md("""## Задание 1. Анализ датасета (Вариант 1: Animation, Romance, Documentary)

Один фильм может принадлежать нескольким жанрам, поэтому разворачиваем список жанров
функцией `explode(split(genres, "|"))`.""")

code('''# Разворачиваем жанры: один фильм -> несколько строк (по жанру)
movies_genres = movies.withColumn("genre", F.explode(F.split(F.col("genres"), "\\\\|")))
movies_genres.select("movieId", "title", "genre").show(8, truncate=False)''')

md("### 1.1 Количество фильмов по жанрам")
code('''(
    movies_genres.groupBy("genre")
    .agg(F.count("*").alias("num_films"))
    .orderBy(F.desc("num_films"))
    .show(50, truncate=False)
)''')

md("""Подготовим статистику рейтингов по каждому фильму и объединим с жанрами
(inner join — остаются только фильмы, у которых есть рейтинги).""")
code('''movie_stats = ratings.groupBy("movieId").agg(
    F.count("*").alias("num_ratings"),
    F.round(F.avg("rating"), 3).alias("avg_rating"),
)

mg = movies_genres.join(movie_stats, "movieId").select(
    "movieId", "title", "genre", "num_ratings", "avg_rating"
).cache()


def show_per_genre(title, order_col, ascending, min_ratings=None):
    print(title)
    for g in VARIANT_GENRES:
        df = mg.filter(F.col("genre") == g)
        if min_ratings is not None:
            df = df.filter(F.col("num_ratings") > min_ratings)
        print(f"--- Жанр: {g} ---")
        (
            df.orderBy(F.col(order_col).asc() if ascending else F.col(order_col).desc())
            .select("movieId", "title", "num_ratings", "avg_rating")
            .show(10, truncate=False)
        )''')

md("### 1.2 Топ-10 фильмов с наибольшим количеством рейтингов")
code('show_per_genre("Топ-10 по наибольшему количеству рейтингов:", "num_ratings", ascending=False)')

md("### 1.3 Топ-10 фильмов с наименьшим количеством рейтингов (но > 10)")
code('show_per_genre("Топ-10 по наименьшему количеству рейтингов (>10):", "num_ratings", ascending=True, min_ratings=MIN_RATINGS)')

md("### 1.4 Топ-10 фильмов с наибольшим средним рейтингом (рейтингов > 10)")
code('show_per_genre("Топ-10 по наибольшему среднему рейтингу (рейтингов >10):", "avg_rating", ascending=False, min_ratings=MIN_RATINGS)')

md("### 1.5 Топ-10 фильмов с наименьшим средним рейтингом (рейтингов > 10)")
code('show_per_genre("Топ-10 по наименьшему среднему рейтингу (рейтингов >10):", "avg_rating", ascending=True, min_ratings=MIN_RATINGS)')

# ---- Task 2 ----
md("""## Задание 2. Коллаборативная фильтрация (Вариант 2: по схожести объектов)

**Item-based CF.** Схожесть между фильмами считаем как косинус между векторами
рейтингов пользователей. Прогноз для пары (пользователь *u*, фильм *i*) —
взвешенное по схожести среднее оценок, которые *u* поставил похожим фильмам:

$$\\hat r_{u,i} = \\frac{\\sum_{j \\in N(i)} sim(i,j)\\, r_{u,j}}{\\sum_{j \\in N(i)} |sim(i,j)|}$$""")

md("### 2.1 Разбиение train/test и базовый RMSE (предсказание среднего)")
code('''train_init, test = ratings.randomSplit([0.8, 0.2], seed=SEED)
train_init.cache(); test.cache()

mean_rating = train_init.agg(F.avg("rating")).first()[0]
print(f"Среднее значение рейтинга на train: {mean_rating:.4f}")

evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating",
                                predictionCol="prediction")
baseline_pred = test.withColumn("prediction", F.lit(mean_rating))
baseline_rmse = evaluator.evaluate(baseline_pred)
print(f"Базовый RMSE (предсказание среднего): {baseline_rmse:.4f}")''')

md("### 2.2 Матрица схожести фильмов (косинусная)")
code('''# Норма вектора рейтингов каждого фильма: sqrt(sum_u r_ui^2)
norms = train_init.groupBy("movieId").agg(
    F.sqrt(F.sum(F.col("rating") ** 2)).alias("norm")
)

# Скалярное произведение по парам фильмов, оценённых одним пользователем (i < j)
a = train_init.alias("a")
b = train_init.alias("b")
pairs = a.join(
    b,
    (F.col("a.userId") == F.col("b.userId")) & (F.col("a.movieId") < F.col("b.movieId")),
)
dot = pairs.groupBy(
    F.col("a.movieId").alias("i"), F.col("b.movieId").alias("j")
).agg(F.sum(F.col("a.rating") * F.col("b.rating")).alias("dot"))

ni = norms.alias("ni"); nj = norms.alias("nj")
sim = (
    dot.join(ni, F.col("i") == F.col("ni.movieId"))
       .join(nj, F.col("j") == F.col("nj.movieId"))
       .withColumn("sim", F.col("dot") / (F.col("ni.norm") * F.col("nj.norm")))
       .select("i", "j", "sim")
)

# Симметризуем матрицу схожести
sim_sym = sim.select(F.col("i").alias("item_i"), F.col("j").alias("item_j"), "sim").union(
    sim.select(F.col("j").alias("item_i"), F.col("i").alias("item_j"), "sim")
).cache()
sim_sym.show(5)''')

md("### 2.3 Прогноз и RMSE item-based CF")
code('''user_train = train_init.select(
    F.col("userId").alias("u"),
    F.col("movieId").alias("item_j"),
    F.col("rating").alias("r"),
)
test_pairs = test.select(
    F.col("userId").alias("u"),
    F.col("movieId").alias("item_i"),
    F.col("rating").alias("actual"),
)

# Для каждой пары (u, item_i) берём похожие фильмы item_j, которые пользователь оценил
joined = (
    test_pairs.join(sim_sym, "item_i")
    .join(user_train, ["u", "item_j"])
)

# Оставляем TOPK ближайших соседей по |sim|
w = Window.partitionBy("u", "item_i").orderBy(F.desc(F.abs(F.col("sim"))))
joined_topk = joined.withColumn("rank", F.row_number().over(w)).filter(
    F.col("rank") <= TOPK_NEIGHBORS
)

pred = joined_topk.groupBy("u", "item_i", "actual").agg(
    (F.sum(F.col("sim") * F.col("r")) / F.sum(F.abs(F.col("sim")))).alias("pred")
)

# Где соседей нет -> среднее; ограничиваем диапазон [0.5, 5.0]
final = (
    test_pairs.join(pred.select("u", "item_i", "pred"), ["u", "item_i"], "left")
    .withColumn("prediction", F.coalesce(F.col("pred"), F.lit(mean_rating)))
    .withColumn("prediction", F.least(F.lit(5.0), F.greatest(F.lit(0.5), F.col("prediction"))))
    .select(F.col("actual").alias("rating"), "prediction")
)

cf_rmse = evaluator.evaluate(final)
print(f"RMSE item-based CF (top-{TOPK_NEIGHBORS} соседей): {cf_rmse:.4f}")''')

# ---- Task 3 ----
md("""## Задание 3. Факторизация матрицы (ALS)

Подбираем модель ALS по минимальному RMSE с помощью кросс-валидации k-folds (k=4).
* Количество факторов (rank): `[5, 10, 15]`
* Регуляризация (regParam): `[0.001, 0.01, 0.1, 1, 10]`

`coldStartStrategy="drop"` отбрасывает NaN для объектов/пользователей,
отсутствовавших в обучающем подмножестве.""")

code('''als = ALS(
    userCol="userId", itemCol="movieId", ratingCol="rating",
    coldStartStrategy="drop", nonnegative=True,
)

param_grid = (
    ParamGridBuilder()
    .addGrid(als.rank, [5, 10, 15])
    .addGrid(als.regParam, [0.001, 0.01, 0.1, 1, 10])
    .build()
)

cv = CrossValidator(
    estimator=als, estimatorParamMaps=param_grid, evaluator=evaluator,
    numFolds=4, seed=SEED, parallelism=4,
)

cv_model = cv.fit(train_init)
best_model = cv_model.bestModel
print(f"Лучшие параметры: rank = {best_model.rank}, "
      f"regParam = {best_model._java_obj.parent().getRegParam()}")''')

code('''print("Средний RMSE по фолдам для каждой комбинации (rank, regParam):")
for params, metric in zip(param_grid, cv_model.avgMetrics):
    print(f"    rank={params[als.rank]:<3} regParam={params[als.regParam]:<7} -> avg RMSE = {metric:.4f}")

als_pred = best_model.transform(test)
als_rmse = evaluator.evaluate(als_pred)
print(f"\\nRMSE лучшей ALS-модели на тесте: {als_rmse:.4f}")''')

md("### Несколько рекомендаций от ALS (пример работы модели)")
code('''best_model.recommendForAllUsers(5).show(5, truncate=False)''')

md("## Сравнение результатов (Задание 3, п.2)")
code('''print("RMSE на тестовом подмножестве:")
print(f"  Базовый (среднее):               {baseline_rmse:.4f}")
print(f"  Item-based коллаб. фильтрация:    {cf_rmse:.4f}")
print(f"  ALS (факторизация матрицы):      {als_rmse:.4f}")
print()
if als_rmse < cf_rmse:
    print("Вывод: ALS даёт меньший RMSE, чем item-based CF — факторизация матрицы")
    print("лучше обобщает скрытые предпочтения и точнее предсказывает рейтинги.")
else:
    print("Вывод: item-based CF даёт меньший RMSE, чем ALS на данном наборе.")''')

code('spark.stop()')

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
with open("hw4_solution.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("hw4_solution.ipynb создан, ячеек:", len(cells))
