"""Генерация Jupyter-ноутбука hw4_solution.ipynb из готовых ячеек."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md('# ДОМАШНЕЕ ЗАДАНИЕ 4. Рекомендательные системы и Spark MLlib\n\n**Вариант:**\n* **Задание 1 → Вариант 1:** Animation, Romance, Documentary\n* **Задание 2 → Вариант 2:** коллаборативная фильтрация по схожести **объектов** (item-based)\n* **Задание 3:** факторизация матрицы ALS + кросс-валидация k-folds (k=4)\n\n**Датасет MovieLens:** сначала небольшой (`ml-latest-small`), затем полный (`ml-latest`).\nЧтобы прогнать полный набор — поменяйте `DATA_PATH` и перезапустите ноутбук.')
code('import math\nimport sys\nfrom pyspark.sql import SparkSession\nfrom pyspark.sql import functions as F\nfrom pyspark.sql.window import Window\nfrom pyspark.ml.recommendation import ALS\nfrom pyspark.ml.evaluation import RegressionEvaluator\nfrom pyspark.ml.tuning import CrossValidator, ParamGridBuilder\nDATA_PATH      = "ml-latest-small"\nSEED           = 42\nVARIANT_GENRES = ["Animation", "Romance", "Documentary"]\nTOPK_NEIGHBORS = 30\nMIN_RATINGS    = 10\nspark = (\n    SparkSession.builder\n    .appName("HW4_RecSys")\n    .config("spark.sql.shuffle.partitions", "16")\n    .config("spark.driver.memory", "4g")\n    .getOrCreate()\n)\nspark.sparkContext.setLogLevel("ERROR")')
code('movies = spark.read.csv(f"{DATA_PATH}/movies.csv", header=True, inferSchema=True)\nratings = (\n    spark.read.csv(f"{DATA_PATH}/ratings.csv", header=True, inferSchema=True)\n    .select("userId", "movieId", "rating")\n)\nprint(f"Датасет: {DATA_PATH}")\nprint(f"Фильмов:   {movies.count()}")\nprint(f"Рейтингов: {ratings.count()}")\nmovies.show(5, truncate=False)\nratings.show(5)')
md('## Задание 1. Анализ датасета (Вариант 1: Animation, Romance, Documentary)\n\nОдин фильм может принадлежать нескольким жанрам, поэтому разворачиваем список жанров\nфункцией `explode(split(genres, "|"))`.')
code('movies_genres = movies.withColumn("genre", F.explode(F.split(F.col("genres"), "\\\\|")))\nmovies_genres.select("movieId", "title", "genre").show(8, truncate=False)')
md('### 1.1 Количество фильмов по жанрам')
code('(\n    movies_genres.groupBy("genre")\n    .agg(F.count("*").alias("num_films"))\n    .orderBy(F.desc("num_films"))\n    .show(50, truncate=False)\n)')
md('Подготовим статистику рейтингов по каждому фильму и объединим с жанрами\n(inner join — остаются только фильмы, у которых есть рейтинги).')
code('movie_stats = ratings.groupBy("movieId").agg(\n    F.count("*").alias("num_ratings"),\n    F.round(F.avg("rating"), 3).alias("avg_rating"),\n)\nmg = movies_genres.join(movie_stats, "movieId").select(\n    "movieId", "title", "genre", "num_ratings", "avg_rating"\n).cache()\ndef show_per_genre(title, order_col, ascending, min_ratings=None):\n    print(title)\n    for g in VARIANT_GENRES:\n        df = mg.filter(F.col("genre") == g)\n        if min_ratings is not None:\n            df = df.filter(F.col("num_ratings") > min_ratings)\n        print(f"--- Жанр: {g} ---")\n        (\n            df.orderBy(F.col(order_col).asc() if ascending else F.col(order_col).desc())\n            .select("movieId", "title", "num_ratings", "avg_rating")\n            .show(10, truncate=False)\n        )')
md('### 1.2 Топ-10 фильмов с наибольшим количеством рейтингов')
code('show_per_genre("Топ-10 по наибольшему количеству рейтингов:", "num_ratings", ascending=False)')
md('### 1.3 Топ-10 фильмов с наименьшим количеством рейтингов (но > 10)')
code('show_per_genre("Топ-10 по наименьшему количеству рейтингов (>10):", "num_ratings", ascending=True, min_ratings=MIN_RATINGS)')
md('### 1.4 Топ-10 фильмов с наибольшим средним рейтингом (рейтингов > 10)')
code('show_per_genre("Топ-10 по наибольшему среднему рейтингу (рейтингов >10):", "avg_rating", ascending=False, min_ratings=MIN_RATINGS)')
md('### 1.5 Топ-10 фильмов с наименьшим средним рейтингом (рейтингов > 10)')
code('show_per_genre("Топ-10 по наименьшему среднему рейтингу (рейтингов >10):", "avg_rating", ascending=True, min_ratings=MIN_RATINGS)')
md('## Задание 2. Коллаборативная фильтрация (Вариант 2: по схожести объектов)\n\n**Item-based CF.** Схожесть между фильмами считаем как косинус между векторами\nрейтингов пользователей. Прогноз для пары (пользователь *u*, фильм *i*) —\nвзвешенное по схожести среднее оценок, которые *u* поставил похожим фильмам:\n\n$$\\hat r_{u,i} = \\frac{\\sum_{j \\in N(i)} sim(i,j)\\, r_{u,j}}{\\sum_{j \\in N(i)} |sim(i,j)|}$$')
md('### 2.1 Разбиение train/test и базовый RMSE (предсказание среднего)')
code('train_init, test = ratings.randomSplit([0.8, 0.2], seed=SEED)\ntrain_init.cache(); test.cache()\nmean_rating = train_init.agg(F.avg("rating")).first()[0]\nprint(f"Среднее значение рейтинга на train: {mean_rating:.4f}")\nevaluator = RegressionEvaluator(metricName="rmse", labelCol="rating",\n                                predictionCol="prediction")\nbaseline_pred = test.withColumn("prediction", F.lit(mean_rating))\nbaseline_rmse = evaluator.evaluate(baseline_pred)\nprint(f"Базовый RMSE (предсказание среднего): {baseline_rmse:.4f}")')
md('### 2.2 Матрица схожести фильмов (косинусная)')
code('norms = train_init.groupBy("movieId").agg(\n    F.sqrt(F.sum(F.col("rating") ** 2)).alias("norm")\n)\na = train_init.alias("a")\nb = train_init.alias("b")\npairs = a.join(\n    b,\n    (F.col("a.userId") == F.col("b.userId")) & (F.col("a.movieId") < F.col("b.movieId")),\n)\ndot = pairs.groupBy(\n    F.col("a.movieId").alias("i"), F.col("b.movieId").alias("j")\n).agg(F.sum(F.col("a.rating") * F.col("b.rating")).alias("dot"))\nni = norms.alias("ni"); nj = norms.alias("nj")\nsim = (\n    dot.join(ni, F.col("i") == F.col("ni.movieId"))\n       .join(nj, F.col("j") == F.col("nj.movieId"))\n       .withColumn("sim", F.col("dot") / (F.col("ni.norm") * F.col("nj.norm")))\n       .select("i", "j", "sim")\n)\nsim_sym = sim.select(F.col("i").alias("item_i"), F.col("j").alias("item_j"), "sim").union(\n    sim.select(F.col("j").alias("item_i"), F.col("i").alias("item_j"), "sim")\n).cache()\nsim_sym.show(5)')
md('### 2.3 Прогноз и RMSE item-based CF')
code('user_train = train_init.select(\n    F.col("userId").alias("u"),\n    F.col("movieId").alias("item_j"),\n    F.col("rating").alias("r"),\n)\ntest_pairs = test.select(\n    F.col("userId").alias("u"),\n    F.col("movieId").alias("item_i"),\n    F.col("rating").alias("actual"),\n)\njoined = (\n    test_pairs.join(sim_sym, "item_i")\n    .join(user_train, ["u", "item_j"])\n)\nw = Window.partitionBy("u", "item_i").orderBy(F.desc(F.abs(F.col("sim"))))\njoined_topk = joined.withColumn("rank", F.row_number().over(w)).filter(\n    F.col("rank") <= TOPK_NEIGHBORS\n)\npred = joined_topk.groupBy("u", "item_i", "actual").agg(\n    (F.sum(F.col("sim") * F.col("r")) / F.sum(F.abs(F.col("sim")))).alias("pred")\n)\nfinal = (\n    test_pairs.join(pred.select("u", "item_i", "pred"), ["u", "item_i"], "left")\n    .withColumn("prediction", F.coalesce(F.col("pred"), F.lit(mean_rating)))\n    .withColumn("prediction", F.least(F.lit(5.0), F.greatest(F.lit(0.5), F.col("prediction"))))\n    .select(F.col("actual").alias("rating"), "prediction")\n)\ncf_rmse = evaluator.evaluate(final)\nprint(f"RMSE item-based CF (top-{TOPK_NEIGHBORS} соседей): {cf_rmse:.4f}")')
md('## Задание 3. Факторизация матрицы (ALS)\n\nПодбираем модель ALS по минимальному RMSE с помощью кросс-валидации k-folds (k=4).\n* Количество факторов (rank): `[5, 10, 15]`\n* Регуляризация (regParam): `[0.001, 0.01, 0.1, 1, 10]`\n\n`coldStartStrategy="drop"` отбрасывает NaN для объектов/пользователей,\nотсутствовавших в обучающем подмножестве.')
code('als = ALS(\n    userCol="userId", itemCol="movieId", ratingCol="rating",\n    coldStartStrategy="drop", nonnegative=True,\n)\nparam_grid = (\n    ParamGridBuilder()\n    .addGrid(als.rank, [5, 10, 15])\n    .addGrid(als.regParam, [0.001, 0.01, 0.1, 1, 10])\n    .build()\n)\ncv = CrossValidator(\n    estimator=als, estimatorParamMaps=param_grid, evaluator=evaluator,\n    numFolds=4, seed=SEED, parallelism=4,\n)\ncv_model = cv.fit(train_init)\nbest_model = cv_model.bestModel\nprint(f"Лучшие параметры: rank = {best_model.rank}, "\n      f"regParam = {best_model._java_obj.parent().getRegParam()}")')
code('print("Средний RMSE по фолдам для каждой комбинации (rank, regParam):")\nfor params, metric in zip(param_grid, cv_model.avgMetrics):\n    print(f"    rank={params[als.rank]:<3} regParam={params[als.regParam]:<7} -> avg RMSE = {metric:.4f}")\nals_pred = best_model.transform(test)\nals_rmse = evaluator.evaluate(als_pred)\nprint(f"\\nRMSE лучшей ALS-модели на тесте: {als_rmse:.4f}")')
md('### Несколько рекомендаций от ALS (пример работы модели)')
code('best_model.recommendForAllUsers(5).show(5, truncate=False)')
md('## Сравнение результатов (Задание 3, п.2)')
code('print("RMSE на тестовом подмножестве:")\nprint(f"  Базовый (среднее):               {baseline_rmse:.4f}")\nprint(f"  Item-based коллаб. фильтрация:    {cf_rmse:.4f}")\nprint(f"  ALS (факторизация матрицы):      {als_rmse:.4f}")\nprint()\nif als_rmse < cf_rmse:\n    print("Вывод: ALS даёт меньший RMSE, чем item-based CF — факторизация матрицы")\n    print("лучше обобщает скрытые предпочтения и точнее предсказывает рейтинги.")\nelse:\n    print("Вывод: item-based CF даёт меньший RMSE, чем ALS на данном наборе.")')
code('spark.stop()')

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
with open("hw4_solution.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("hw4_solution.ipynb создан, ячеек:", len(cells))
