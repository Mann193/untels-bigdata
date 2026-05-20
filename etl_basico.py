import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, trim, count, desc, when, sum as spark_sum
from pyspark.sql import Row

# 1. Iniciar Spark
print("Iniciando SparkSession...")
spark = SparkSession.builder \
    .appName("Retail Limpieza y Análisis") \
    .master("spark://spark-master:7077") \
    .config("spark.hadoop.fs.defaultFS", "hdfs://namenode:9000") \
    .getOrCreate()

# 2. Cargar CSV desde HDFS
print("Cargando datos desde HDFS...")
df = spark.read.format("csv") \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .load("hdfs://namenode:9000/online_retail_Modi.csv")

print(f"Total de filas iniciales: {df.count()}")
print(f"Columnas: {df.columns}")

# 3. Calcular la moda de 'Country'
print("Calculando moda de la columna 'Country'...")
mode_country_row = df.filter(trim(col("Country")) != "") \
    .groupBy("Country").agg(count("*").alias("count")) \
    .orderBy(desc("count")).first()

mode_country = mode_country_row["Country"] if mode_country_row else "Unknown"
print(f"Moda de 'Country': {mode_country}")

# 4. Rellenar valores faltantes en 'Country'
print("Rellenando 'Country' faltantes con la moda...")
df_filled = df.withColumn(
    "Country",
    when((col("Country").isNull()) | (trim(col("Country")) == ""), mode_country).otherwise(col("Country"))
)

# 5. Mostrar filas corregidas en 'Country'
print("Filas donde 'Country' fue rellenado con la moda:")
df_country_corrected = df_filled.join(
    df.withColumnRenamed("Country", "Original_Country"),
    on=[c for c in df.columns if c != "Country"],
    how="inner"
).filter((col("Original_Country").isNull()) | (trim(col("Original_Country")) == "")) \
.drop("Original_Country") \
.limit(20)

df_country_corrected.show(truncate=False)

# 6. Eliminar filas con nulos (excepto 'Country')
print("Eliminando filas con nulos en columnas distintas a 'Country'...")
cols_check = [c for c in df.columns if c != "Country"]
condition = None
for c in cols_check:
    cond = (col(c).isNull()) | (trim(col(c).cast("string")) == "")
    condition = cond if condition is None else (condition | cond)

df_eliminadas = df_filled.filter(condition)
print("Filas eliminadas por datos nulos o vacíos:")
df_eliminadas.show(20, truncate=False)

df_cleaned = df_filled.filter(~condition)
print(f"Filas restantes luego de limpiar nulos: {df_cleaned.count()}")

# 7. Eliminar duplicados
print("Eliminando duplicados...")
df_cleaned = df_cleaned.dropDuplicates()
print(f"Total tras eliminar duplicados: {df_cleaned.count()}")

# 8. Calcular columna TotalVenta
print("Agregando columna 'TotalVenta'...")
df_cleaned = df_cleaned.withColumn("TotalVenta", col("Quantity").cast("double") * col("UnitPrice").cast("double"))

# 9. Ordenar por cantidad
print("Ordenando por 'Quantity' descendente...")
df_cleaned = df_cleaned.orderBy(col("Quantity").cast("int").desc())

# 10. Calcular cuartiles y asignar Tipo_precio
print("Calculando cuartiles Q1 y Q3...")
quantiles = df_cleaned.approxQuantile("UnitPrice", [0.25, 0.75], 0.0)
q1, q3 = quantiles
print(f"Q1={q1}, Q3={q3}")

print("Asignando etiqueta 'Tipo_precio'...")
df_cleaned = df_cleaned.withColumn(
    "Tipo_precio",
    when(col("UnitPrice") <= q1, "Bajo")
    .when((col("UnitPrice") > q1) & (col("UnitPrice") <= q3), "Medio")
    .otherwise("Alto")
)

# 11. Agregar fila dummy
print("Insertando fila dummy 'LECHE GLORIA'...")
dummy_row = Row(
    InvoiceNo="6000000",
    StockCode="25000",
    Description="LECHE GLORIA",
    Quantity=33,
    InvoiceDate="1/12/2010 08:30",
    UnitPrice=1.95,
    CustomerID="12583",
    Country="Singapore",
    TotalVenta=33 * 1.95,
    Tipo_precio="Medio"
)
df_final = df_cleaned.union(spark.createDataFrame([dummy_row]))

# 12. Filtrar ventas válidas
print("Filtrando ventas negativas o incompletas...")
df_valid = df_final.filter(
    (col("Quantity") > 0) & (col("UnitPrice") > 0)
)
print(f"Total de ventas válidas: {df_valid.count()}")

# 13. Resumen por producto
print("Top 10 productos más vendidos:")
df_valid.groupBy("Description") \
    .agg(spark_sum("TotalVenta").alias("TotalVendido")) \
    .orderBy(desc("TotalVendido")) \
    .show(10, truncate=False)

# 14. Resumen por cliente
print("Top 10 clientes con mayor compra:")
df_valid.groupBy("CustomerID") \
    .agg(spark_sum("TotalVenta").alias("TotalCliente")) \
    .orderBy(desc("TotalCliente")) \
    .show(10, truncate=False)

# 15. Guardar resultado en HDFS un solo csv
print("Guardando archivo final en HDFS un solo csv...")
df_valid.coalesce(1).write \
    .option("header", "true") \
    .mode("overwrite") \
    .csv("hdfs://namenode:9000/ventas_limpias_final_unico")

# 16. Finalizar sesión
print("Proceso completo. Cerrando sesión de Spark.")
spark.stop()