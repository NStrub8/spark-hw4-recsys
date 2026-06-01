import math
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "ml-latest-small"
SEED = 42
VARIANT_GENRES = ["Animation", "Romance", "Documentary"]
TOPK_NEIGHBORS = 30
MIN_RATINGS = 10
spark = (
    SparkSession.builder
    .appName("HW4_RecSys")
    .config("spark.sql.shuffle.partitions", "16")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")
def header(text):
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)
movies = spark.read.csv(f"{DATA_PATH}/movies.csv", header=True, inferSchema=True)
ratings = (
    spark.read.csv(f"{DATA_PATH}/ratings.csv", header=True, inferSchema=True)
    .select("userId", "movieId", "rating")
)
header(f"Датасет: {DATA_PATH}")
print(f"Фильмов:   {movies.count()}")
print(f"Рейтингов: {ratings.count()}")
header("ЗАДАНИЕ 1. Анализ датасета")
movies_genres = movies.withColumn("genre", F.explode(F.split(F.col("genres"), "\\|")))
print("\n[1.1] Количество фильмов по жанрам:")
(
    movies_genres.groupBy("genre")
    .agg(F.count("*").alias("num_films"))
    .orderBy(F.desc("num_films"))
    .show(50, truncate=False)
)
movie_stats = ratings.groupBy("movieId").agg(
    F.count("*").alias("num_ratings"),
    F.round(F.avg("rating"), 3).alias("avg_rating"),
)
mg = movies_genres.join(movie_stats, "movieId").select(
    "movieId", "title", "genre", "num_ratings", "avg_rating"
)
def show_per_genre(title, order_col, ascending, min_ratings=None):
    print(f"\n{title}")
    for g in VARIANT_GENRES:
        df = mg.filter(F.col("genre") == g)
        if min_ratings is not None:
            df = df.filter(F.col("num_ratings") > min_ratings)
        print(f"\n--- Жанр: {g} ---")
        (
            df.orderBy(F.col(order_col).asc() if ascending else F.col(order_col).desc())
            .select("movieId", "title", "num_ratings", "avg_rating")
            .show(10, truncate=False)
        )
show_per_genre("[1.2] Топ-10 по наибольшему количеству рейтингов:",
               "num_ratings", ascending=False)
show_per_genre("[1.3] Топ-10 по наименьшему количеству рейтингов (>10):",
               "num_ratings", ascending=True, min_ratings=MIN_RATINGS)
show_per_genre("[1.4] Топ-10 по наибольшему среднему рейтингу (рейтингов >10):",
               "avg_rating", ascending=False, min_ratings=MIN_RATINGS)
show_per_genre("[1.5] Топ-10 по наименьшему среднему рейтингу (рейтингов >10):",
               "avg_rating", ascending=True, min_ratings=MIN_RATINGS)
header("ЗАДАНИЕ 2. Коллаборативная фильтрация (item-based)")
train_init, test = ratings.randomSplit([0.8, 0.2], seed=SEED)
train_init.cache()
test.cache()
mean_rating = train_init.agg(F.avg("rating")).first()[0]
print(f"\n[2.1] Среднее значение рейтинга на train: {mean_rating:.4f}")
evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating",
                                predictionCol="prediction")
baseline_pred = test.withColumn("prediction", F.lit(mean_rating))
baseline_rmse = evaluator.evaluate(baseline_pred)
print(f"[2.1] Базовый RMSE (предсказание среднего): {baseline_rmse:.4f}")
norms = train_init.groupBy("movieId").agg(
    F.sqrt(F.sum(F.col("rating") ** 2)).alias("norm")
)
a = train_init.alias("a")
b = train_init.alias("b")
pairs = a.join(
    b,
    (F.col("a.userId") == F.col("b.userId")) & (F.col("a.movieId") < F.col("b.movieId")),
)
dot = pairs.groupBy(
    F.col("a.movieId").alias("i"), F.col("b.movieId").alias("j")
).agg(F.sum(F.col("a.rating") * F.col("b.rating")).alias("dot"))
ni = norms.alias("ni")
nj = norms.alias("nj")
sim = (
    dot.join(ni, F.col("i") == F.col("ni.movieId"))
    .join(nj, F.col("j") == F.col("nj.movieId"))
    .withColumn("sim", F.col("dot") / (F.col("ni.norm") * F.col("nj.norm")))
    .select("i", "j", "sim")
)
sim_sym = sim.select(
    F.col("i").alias("item_i"), F.col("j").alias("item_j"), "sim"
).union(
    sim.select(F.col("j").alias("item_i"), F.col("i").alias("item_j"), "sim")
).cache()
user_train = train_init.select(
    F.col("userId").alias("u"),
    F.col("movieId").alias("item_j"),
    F.col("rating").alias("r"),
)
test_pairs = test.select(
    F.col("userId").alias("u"),
    F.col("movieId").alias("item_i"),
    F.col("rating").alias("actual"),
)
joined = (
    test_pairs.join(sim_sym, "item_i")
    .join(user_train, ["u", "item_j"])
)
w = Window.partitionBy("u", "item_i").orderBy(F.desc(F.abs(F.col("sim"))))
joined_topk = joined.withColumn("rank", F.row_number().over(w)).filter(
    F.col("rank") <= TOPK_NEIGHBORS
)
pred = joined_topk.groupBy("u", "item_i", "actual").agg(
    (F.sum(F.col("sim") * F.col("r")) / F.sum(F.abs(F.col("sim")))).alias("pred")
)
final = (
    test_pairs.join(pred.select("u", "item_i", "pred"), ["u", "item_i"], "left")
    .withColumn("prediction", F.coalesce(F.col("pred"), F.lit(mean_rating)))
    .withColumn("prediction", F.least(F.lit(5.0), F.greatest(F.lit(0.5), F.col("prediction"))))
    .select(F.col("actual").alias("rating"), "prediction")
)
cf_rmse = evaluator.evaluate(final)
print(f"\n[2.3] RMSE item-based коллаборативной фильтрации (top-{TOPK_NEIGHBORS} соседей): {cf_rmse:.4f}")
header("ЗАДАНИЕ 3. Факторизация матрицы (ALS)")
als = ALS(
    userCol="userId",
    itemCol="movieId",
    ratingCol="rating",
    coldStartStrategy="drop",
    nonnegative=True,
)
param_grid = (
    ParamGridBuilder()
    .addGrid(als.rank, [5, 10, 15])
    .addGrid(als.regParam, [0.001, 0.01, 0.1, 1, 10])
    .build()
)
cv = CrossValidator(
    estimator=als,
    estimatorParamMaps=param_grid,
    evaluator=evaluator,
    numFolds=4,
    seed=SEED,
    parallelism=4,
)
print("\n[3.1] Подбор ALS по кросс-валидации (k=4), это может занять время...")
cv_model = cv.fit(train_init)
best_model = cv_model.bestModel
print(f"[3.1] Лучшие параметры: rank = {best_model.rank}, "
      f"regParam = {best_model._java_obj.parent().getRegParam()}")
print("\n[3.1] Средний RMSE по фолдам для каждой комбинации (rank, regParam):")
for params, metric in zip(param_grid, cv_model.avgMetrics):
    rank = params[als.rank]
    reg = params[als.regParam]
    print(f"    rank={rank:<3} regParam={reg:<7} -> avg RMSE = {metric:.4f}")
als_pred = best_model.transform(test)
als_rmse = evaluator.evaluate(als_pred)
print(f"\n[3.1] RMSE лучшей ALS-модели на тесте: {als_rmse:.4f}")
header("СРАВНЕНИЕ РЕЗУЛЬТАТОВ (RMSE на тесте)")
print(f"  Базовый (среднее):                    {baseline_rmse:.4f}")
print(f"  Item-based коллаб. фильтрация:         {cf_rmse:.4f}")
print(f"  ALS (факторизация матрицы):           {als_rmse:.4f}")
print()
if als_rmse < cf_rmse:
    print("  Вывод: ALS (факторизация матрицы) даёт меньший RMSE, чем item-based CF.")
else:
    print("  Вывод: item-based CF даёт меньший RMSE, чем ALS.")
spark.stop()
