"""Проверка обработки CSV, размер которого превышает лимит памяти контейнера."""
import argparse
import csv
import shutil
import tempfile
from pathlib import Path
from time import perf_counter

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

from ..config import REPORTS, source_path
from .paths import ARTIFACTS, write_json

MIB = 1024 ** 2


def memory_limit():
    # cgroup v2 и v1. Значение max означает отсутствие установленного лимита.
    for p in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        path = Path(p)
        if path.exists():
            value = path.read_text().strip()
            if value.isdigit() and int(value) < 2 ** 60:
                return int(value)
    return None


def create_shards(source, directory, target_mib):
    # Исходный AI4I мал; создаём повторные копии только для нагрузочного теста.
    with source.open("rb") as file:
        header = file.readline()
        payload = file.read()
    if not payload:
        raise ValueError("Исходный CSV пуст.")
    if not payload.endswith(b"\n"):
        payload += b"\n"

    target = target_mib * MIB
    if shutil.disk_usage(directory).free < target + 128 * MIB:
        raise RuntimeError("Недостаточно места для временных CSV-файлов.")

    total = 0
    paths = []
    repeats = 0
    while total < target:
        path = Path(directory) / f"part_{len(paths):04d}.csv"
        with path.open("wb") as file:
            file.write(header)
            size = len(header)
            while size < 32 * MIB and total + size < target:
                file.write(payload)
                size += len(payload)
                repeats += 1
        total += path.stat().st_size
        paths.append(path)

    # В AI4I каждая запись представлена одной строкой.
    return paths, repeats * payload.count(b"\n")


def benchmark(target_mib, smoke):
    limit = memory_limit()
    if not smoke and (limit is None or target_mib * MIB <= limit):
        raise RuntimeError("Для полного теста CSV должен быть больше лимита памяти контейнера.")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    source = source_path()
    with source.open(encoding="utf-8-sig", newline="") as file:
        columns = next(csv.reader(file))

    types = {
        "Machine failure": IntegerType(),
        "Torque [Nm]": DoubleType(),
    }
    schema = StructType([StructField(c, types.get(c, StringType()), True) for c in columns])

    spark = (
        SparkSession.builder.master("local[2]")
        .appName("RGR AI4I out-of-core")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        # Временные файлы удаляются даже при ошибке Spark.
        with tempfile.TemporaryDirectory(prefix="spark_benchmark_", dir=ARTIFACTS) as tmp:
            start = perf_counter()
            paths, expected_rows = create_shards(source, tmp, target_mib)
            generation_seconds = perf_counter() - start
            total_bytes = sum(p.stat().st_size for p in paths)
            sizes = sorted({1, max(1, len(paths) // 4), len(paths)})
            measurements = []

            for n in sizes:
                selected = paths[:n]
                byte_count = sum(p.stat().st_size for p in selected)
                start = perf_counter()
                df = spark.read.option("header", True).schema(schema).csv([str(p) for p in selected])
                # collect() используется только после агрегации, для нескольких групп.
                groups = df.groupBy("Type").agg(
                    F.count("*").alias("records"),
                    F.sum("Machine failure").alias("failures"),
                    F.avg("Torque [Nm]").alias("mean_torque"),
                ).collect()
                seconds = perf_counter() - start
                records = sum(row["records"] for row in groups)
                measurements.append({
                    "files": n,
                    "bytes": byte_count,
                    "records": records,
                    "seconds": seconds,
                    "mib_per_second": byte_count / MIB / seconds,
                })
                print(f"{byte_count / MIB:.1f} MiB, {records:,} строк, {seconds:.2f} с", flush=True)

            if measurements[-1]["records"] != expected_rows:
                raise RuntimeError("Число обработанных строк отличается от сгенерированного.")
            write_json(REPORTS / "stage04_spark.json", {
                "memory_limit_bytes": limit,
                "input_bytes": total_bytes,
                "larger_than_memory": bool(limit is not None and total_bytes > limit),
                "smoke_test": smoke,
                "generation_seconds": generation_seconds,
                "measurements": measurements,
                "group_results": [row.asDict() for row in groups],
                "spark_version": spark.version,
            })
    finally:
        spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size-mib", type=int, default=2304)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.size_mib < 1:
        parser.error("--size-mib должен быть положительным")
    benchmark(args.size_mib, args.smoke)
