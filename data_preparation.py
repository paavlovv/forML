"""
Data preparation: ClickHouse (или заглушка) → батчи 5k → чистка → агрегация → Parquet в Object Storage.

Поток (прод, CLICKHOUSE_STUB не задан):
  1. ClickHouse через clickhouse-connect (host/port/user/password, TLS по CLICKHOUSE_SECURE).
  2. Окно [PIPELINE_WINDOW_START, PIPELINE_WINDOW_END) в ISO; иначе предыдущий календарный час.
  3. События батчами по 5000 (keyset по event_timestamp, event_id); боты — отдельный запрос в том же окне.
  4. Чистка батчей (дедуп, b2c, lookback, веса) → временные cleaned Parquet.
  5. Агрегация pandas → interactions; items — SELECT из CLICKHOUSE_ITEMS_TABLE.
  6. Загрузка в Yandex Object Storage: S3_BUCKET, AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY
     (или YC_ACCESS_KEY_ID / YC_SECRET_ACCESS_KEY), S3_ENDPOINT_URL (по умолчанию storage.yandexcloud.net),
     S3_PREFIX. Без ключей — предупреждение, файлы только локально (если включено сохранение).

Поток (CLICKHOUSE_STUB=1 / true / yes):
  Без подключения к кластеру: синтетические батчи по 5k в том же окне, боты не симулируются,
  каталог items — фиксированный DataFrame; дальше тот же clean → aggregate → S3.

Локальная отладка на CSV:
  LOCAL_DEV=1 или python data_preparation.py --local → data/raw → data/processed/.

См. load_config_from_env() для полного списка переменных.
"""

from __future__ import annotations

import argparse
import glob
import io
import logging
import os
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator, Optional, cast

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Константы бизнес-логики (как в исходном пайплайне)
# ---------------------------------------------------------------------------
BATCH_SIZE = 5000
DAYS_LOOKBACK = 90
BOT_THRESHOLD = 500
MIN_INTERACTIONS = 3

WEIGHT_MAP = {"view": 1, "like": 2, "purchase": 3}

# Схема interactions.parquet в Object Storage (после агрегации)
INTERACTIONS_COLUMNS = ["user_id", "item_id", "event_type", "weight", "event_date"]

RAW_DIR = "data/raw"
CLEANED_DIR = "data/cleaned"
PROCESSED_DIR = "data/processed"

# Имена таблиц в ClickHouse (переопределяются env)
DEFAULT_EVENTS_TABLE = "raw_events"
DEFAULT_ITEMS_TABLE = "items"

S3_ENDPOINT_YANDEX = "https://storage.yandexcloud.net"


# ---------------------------------------------------------------------------
# Конфиг из окружения
# ---------------------------------------------------------------------------
def load_config_from_env() -> dict[str, Any]:
    return {
        "ch_host": os.environ.get("CLICKHOUSE_HOST", ""),
        "ch_port": int(os.environ.get("CLICKHOUSE_PORT", "8443")),
        "ch_user": os.environ.get("CLICKHOUSE_USER", ""),
        "ch_password": os.environ.get("CLICKHOUSE_PASSWORD", ""),
        "ch_database": os.environ.get("CLICKHOUSE_DATABASE", "default"),
        "ch_secure": os.environ.get("CLICKHOUSE_SECURE", "1") not in ("0", "false", "False"),
        "ch_events_table": os.environ.get("CLICKHOUSE_EVENTS_TABLE", DEFAULT_EVENTS_TABLE),
        "ch_items_table": os.environ.get("CLICKHOUSE_ITEMS_TABLE", DEFAULT_ITEMS_TABLE),
        "s3_endpoint": os.environ.get("S3_ENDPOINT_URL", S3_ENDPOINT_YANDEX),
        "s3_bucket": os.environ.get("S3_BUCKET", ""),
        "s3_prefix": os.environ.get("S3_PREFIX", "forML/processed/").strip("/") + "/",
        "s3_access_key": os.environ.get("AWS_ACCESS_KEY_ID", os.environ.get("YC_ACCESS_KEY_ID", "")),
        "s3_secret_key": os.environ.get("AWS_SECRET_ACCESS_KEY", os.environ.get("YC_SECRET_ACCESS_KEY", "")),
        "window_start": os.environ.get("PIPELINE_WINDOW_START", ""),
        "window_end": os.environ.get("PIPELINE_WINDOW_END", ""),
        "ch_stub": os.environ.get("CLICKHOUSE_STUB", "").lower() in ("1", "true", "yes"),
    }


def _parse_iso(ts: str) -> pd.Timestamp:
    out = cast(pd.Timestamp, pd.Timestamp(ts))
    if out is pd.NaT:
        raise ValueError(f"Invalid timestamp: {ts!r}")
    return out


# ---------------------------------------------------------------------------
# ClickHouse: клиент и выборки
# ---------------------------------------------------------------------------
def get_clickhouse_client(cfg: dict[str, Any]):
    import clickhouse_connect  # type: ignore[import-untyped]

    if not cfg["ch_host"] or not cfg["ch_user"]:
        raise RuntimeError("Задайте CLICKHOUSE_HOST и CLICKHOUSE_USER (и при необходимости PASSWORD).")

    pwd = cfg["ch_password"] if cfg["ch_password"] else ""
    return clickhouse_connect.get_client(
        host=cfg["ch_host"],
        port=cfg["ch_port"],
        username=cfg["ch_user"],
        password=pwd,
        database=cfg["ch_database"],
        secure=cfg["ch_secure"],
    )


def _ts_to_py(ts: pd.Timestamp):
    """Параметры DateTime для clickhouse-connect — лучше передавать datetime."""
    return ts.to_pydatetime()


def fetch_bot_user_ids(client, cfg: dict[str, Any], start: pd.Timestamp, end: pd.Timestamp) -> set[int]:
    """Пользователи с числом событий в окне > BOT_THRESHOLD."""
    db = cfg["ch_database"]
    table = cfg["ch_events_table"]
    q = f"""
    SELECT user_id
    FROM `{db}`.`{table}`
    WHERE event_timestamp >= {{start:DateTime}} AND event_timestamp < {{end:DateTime}}
      AND user_id IS NOT NULL
    GROUP BY user_id
    HAVING count() > {BOT_THRESHOLD}
    """
    result = client.query(
        q,
        parameters={"start": _ts_to_py(start), "end": _ts_to_py(end)},
    )
    if not result.result_rows:
        return set()
    return {int(r[0]) for r in result.result_rows}


def iter_event_batches(
    client,
    cfg: dict[str, Any],
    start: pd.Timestamp,
    end: pd.Timestamp,
    batch_size: int = BATCH_SIZE,
) -> Iterator[pd.DataFrame]:
    """
    Батчи сырых строк за [start, end) с сортировкой по (event_timestamp, event_id)
    и keyset: следующая порция строго после последней пары (last_ts, last_id).
    """
    db = cfg["ch_database"]
    table = cfg["ch_events_table"]

    last_ts: Optional[pd.Timestamp] = None
    last_id: Optional[int] = None

    while True:
        if last_ts is None:
            q = f"""
            SELECT
                event_id, user_id, session_id, item_id, event_type,
                event_timestamp, device, account_type
            FROM `{db}`.`{table}`
            WHERE event_timestamp >= {{start:DateTime}} AND event_timestamp < {{end:DateTime}}
            ORDER BY event_timestamp, event_id
            LIMIT {batch_size}
            """
            params: dict = {"start": _ts_to_py(start), "end": _ts_to_py(end)}
        else:
            q = f"""
            SELECT
                event_id, user_id, session_id, item_id, event_type,
                event_timestamp, device, account_type
            FROM `{db}`.`{table}`
            WHERE event_timestamp >= {{start:DateTime}} AND event_timestamp < {{end:DateTime}}
              AND (
                    event_timestamp > {{last_ts:DateTime}}
                    OR (event_timestamp = {{last_ts:DateTime}} AND event_id > {{last_id:UInt64}})
                  )
            ORDER BY event_timestamp, event_id
            LIMIT {batch_size}
            """
            assert last_id is not None
            params = {
                "start": _ts_to_py(start),
                "end": _ts_to_py(end),
                "last_ts": _ts_to_py(last_ts),
                "last_id": int(last_id),
            }

        result = client.query(q, parameters=params)
        df = result.result_df
        if df is None or df.empty:
            break

        # нормализуем тип времени для pandas
        if "event_timestamp" in df.columns:
            df["event_timestamp"] = pd.to_datetime(df["event_timestamp"])

        yield df

        last_row = df.iloc[-1]
        last_ts = pd.Timestamp(last_row["event_timestamp"])  # type: ignore[arg-type]
        last_id = int(last_row["event_id"])
        if len(df) < batch_size:
            break


def fetch_items_dataframe(client, cfg: dict[str, Any]) -> pd.DataFrame:
    db = cfg["ch_database"]
    table = cfg["ch_items_table"]
    q = f"""
    SELECT
        item_id,
        category_name,
        description,
        tags,
        price,
        vendor_code,
        is_deleted
    FROM `{db}`.`{table}`
    """
    result = client.query(q)
    return result.result_df


# ---------------------------------------------------------------------------
# Очистка (один батч / один DataFrame)
# ---------------------------------------------------------------------------
def clean_events_dataframe(
    chunk: pd.DataFrame,
    bot_ids: set[int],
    cutoff_date: pd.Timestamp,
) -> Optional[pd.DataFrame]:
    if chunk.empty:
        return None

    df: pd.DataFrame = chunk.copy()
    df = df.drop_duplicates(subset=["user_id", "item_id", "event_timestamp"])
    df = df.dropna(subset=["user_id"])
    df["user_id"] = df["user_id"].astype(int)
    df = df.loc[~df["user_id"].isin(list(bot_ids))]
    df = df.loc[df["account_type"] == "b2c"]

    df["event_timestamp"] = pd.to_datetime(df["event_timestamp"])
    df = df.loc[df["event_timestamp"] >= cutoff_date]
    if df.empty:
        return None

    w = df["event_type"].apply(lambda t: WEIGHT_MAP.get(str(t), 0)).astype(int)
    df = df.assign(weight=w, event_date=df["event_timestamp"].dt.date)
    return cast(pd.DataFrame, df.loc[:, ["user_id", "item_id", "event_type", "weight", "event_date"]])


def write_cleaned_batches_from_clickhouse(
    client,
    cfg: dict[str, Any],
    start: pd.Timestamp,
    end: pd.Timestamp,
    out_dir: str,
) -> int:
    """Пишет cleaned/*.parquet в out_dir; возвращает число файлов."""
    cutoff_date = cast(pd.Timestamp, pd.Timestamp.now() - pd.Timedelta(days=DAYS_LOOKBACK))
    bot_ids = fetch_bot_user_ids(client, cfg, start, end)
    log.info("Боты в окне [%s, %s): %d", start, end, len(bot_ids))

    for f in glob.glob(f"{out_dir}/*.parquet"):
        os.remove(f)

    n_files = 0
    stats = dict(total=0, kept=0)

    for batch_idx, raw in enumerate(iter_event_batches(client, cfg, start, end)):
        stats["total"] += len(raw)
        cleaned = clean_events_dataframe(raw, bot_ids, cutoff_date)
        if cleaned is None or cleaned.empty:
            continue
        stats["kept"] += len(cleaned)
        path = os.path.join(out_dir, f"batch_{batch_idx:05d}.parquet")
        cleaned.to_parquet(path, index=False)
        n_files += 1
        log.info("  batch %d: %d строк → %s", batch_idx, len(cleaned), path)

    log.info("Сырых строк в окне: %d, после чистки в Parquet: %d", stats["total"], stats["kept"])
    return n_files


# ---------------------------------------------------------------------------
# Заглушка ClickHouse: те же колонки и батчи по 5k без реального кластера
# ---------------------------------------------------------------------------
def iter_stub_event_batches(
    start: pd.Timestamp,
    end: pd.Timestamp,
    batch_size: int = BATCH_SIZE,
) -> Iterator[pd.DataFrame]:
    """Синтетические события в [start, end), порциями не больше batch_size."""
    span_sec = max(1.0, float((end - start).total_seconds()))
    total_rows = batch_size * 2 + 1000
    event_types = ["view", "like", "purchase"]
    rng = np.random.default_rng(42)
    user_pool = list(range(1, 300))
    item_pool = list(range(1, 80))
    offset = 0
    event_id = int(start.timestamp()) % 900_000_000

    while offset < total_rows:
        n = min(batch_size, total_rows - offset)
        rows = []
        for i in range(n):
            frac = (offset + i) / max(total_rows - 1, 1)
            sec = (frac * (span_sec - 1)) % span_sec
            ts = start + pd.Timedelta(seconds=float(sec))
            uid = int(user_pool[(offset + i) % len(user_pool)])
            et = event_types[(offset + i) % len(event_types)]
            rows.append(
                {
                    "event_id": event_id,
                    "user_id": uid,
                    "session_id": f"stub_sess_{uid}_{offset + i}",
                    "item_id": int(item_pool[(offset + i * 7) % len(item_pool)]),
                    "event_type": et,
                    "event_timestamp": ts,
                    "device": "mobile" if (offset + i) % 2 == 0 else "desktop",
                    "account_type": "b2c",
                }
            )
            event_id += 1 + int(rng.integers(0, 2))
        offset += n
        yield pd.DataFrame(rows)


def stub_fetch_items_dataframe() -> pd.DataFrame:
    """Минимальный каталог для прохождения clean_items_dataframe."""
    return pd.DataFrame(
        [
            {
                "item_id": i,
                "category_name": "stub",
                "description": f"stub item {i}",
                "tags": "stub",
                "price": 100 + i,
                "vendor_code": f"ST-{i:03d}",
                "is_deleted": i % 25 == 0,
            }
            for i in range(1, 51)
        ]
    )


def write_cleaned_batches_from_stub(
    start: pd.Timestamp,
    end: pd.Timestamp,
    out_dir: str,
    batch_size: int = BATCH_SIZE,
) -> int:
    """Как write_cleaned_batches_from_clickhouse, но источник — синтетика; ботов нет."""
    cutoff_date = cast(pd.Timestamp, pd.Timestamp.now() - pd.Timedelta(days=DAYS_LOOKBACK))
    bot_ids: set[int] = set()
    log.info("CLICKHOUSE_STUB: боты не симулируются (0)")

    for f in glob.glob(f"{out_dir}/*.parquet"):
        os.remove(f)

    n_files = 0
    stats = dict(total=0, kept=0)

    for batch_idx, raw in enumerate(iter_stub_event_batches(start, end, batch_size)):
        stats["total"] += len(raw)
        cleaned = clean_events_dataframe(raw, bot_ids, cutoff_date)
        if cleaned is None or cleaned.empty:
            continue
        stats["kept"] += len(cleaned)
        path = os.path.join(out_dir, f"batch_{batch_idx:05d}.parquet")
        cleaned.to_parquet(path, index=False)
        n_files += 1
        log.info("  stub batch %d: %d строк → %s", batch_idx, len(cleaned), path)

    log.info("STUB: сырых строк: %d, после чистки: %d", stats["total"], stats["kept"])
    return n_files


# ---------------------------------------------------------------------------
# Схема выгрузки interactions (контракт с витриной / downstream)
# ---------------------------------------------------------------------------
def finalize_interactions_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    user_id, item_id — int; event_type — строка (view | like | purchase);
    weight — 1/2/3 из маппинга; event_date — календарная дата (в Parquet — день, без времени суток).
    """
    if df.empty:
        return pd.DataFrame(
            {
                "user_id": pd.Series(dtype="int64"),
                "item_id": pd.Series(dtype="int64"),
                "event_type": pd.Series(dtype="string"),
                "weight": pd.Series(dtype="int64"),
                "event_date": pd.Series(dtype="datetime64[ns]"),
            }
        )
    out = df.loc[:, INTERACTIONS_COLUMNS].copy()
    out["user_id"] = out["user_id"].astype("int64")
    out["item_id"] = out["item_id"].astype("int64")
    out["event_type"] = out["event_type"].astype("string")
    out["weight"] = out["weight"].astype("int64")
    out["event_date"] = pd.to_datetime(out["event_date"]).dt.normalize()
    return out


# ---------------------------------------------------------------------------
# Агрегация (pandas — без DuckDB: тот же GROUP BY и фильтр по числу пар)
# ---------------------------------------------------------------------------
def aggregate_interactions_from_parquet(cleaned_glob: str) -> pd.DataFrame:
    """
    Читает все cleaned Parquet по маске, объединяет и агрегирует:
    GROUP BY user_id, item_id, event_type → MAX(weight), MAX(event_date);
    оставляет пользователей с >= MIN_INTERACTIONS строками в агрегате.
    """
    paths = sorted(glob.glob(cleaned_glob))
    log.info("Агрегация pandas: %d файлов по %s", len(paths), cleaned_glob)
    if not paths:
        return finalize_interactions_schema(pd.DataFrame())

    all_events = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    aggregated = (
        all_events.groupby(["user_id", "item_id", "event_type"], as_index=False)
        .agg(weight=("weight", "max"), event_date=("event_date", "max"))
    )
    per_user = aggregated.groupby("user_id").size().to_frame("_ic").reset_index()
    merged = aggregated.merge(per_user, on="user_id", how="left")
    df = (
        merged.loc[merged["_ic"] >= MIN_INTERACTIONS]
        .drop(columns=["_ic"])
        .sort_values(by=["user_id", "item_id"])
        .reset_index(drop=True)
    )

    log.info("  Строк: %d, пользователей: %d, товаров: %d",
             len(df), df["user_id"].nunique(), df["item_id"].nunique())
    return finalize_interactions_schema(df)


def clean_items_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.loc[~df["is_deleted"]].copy()
    df = df.drop(columns=["price", "vendor_code", "is_deleted"])
    df["category"] = df["category_name"]
    df = df.drop(columns=["category_name"])
    log.info("Товары: %d → %d", before, len(df))
    return df


# ---------------------------------------------------------------------------
# Object Storage (S3)
# ---------------------------------------------------------------------------
def upload_parquet_to_s3(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    object_name: str,
) -> None:
    import boto3  # type: ignore[import-untyped]

    if not cfg["s3_bucket"] or not cfg["s3_access_key"]:
        log.warning("S3_BUCKET / ключи не заданы — пропуск загрузки в Object Storage для %s", object_name)
        return

    key = f"{cfg['s3_prefix']}{object_name}"
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    body = buf.getvalue()

    client = boto3.client(
        "s3",
        endpoint_url=cfg["s3_endpoint"],
        aws_access_key_id=cfg["s3_access_key"],
        aws_secret_access_key=cfg["s3_secret_key"],
    )
    client.put_object(Bucket=cfg["s3_bucket"], Key=key, Body=body)
    log.info("Загружено s3://%s/%s (%d байт)", cfg["s3_bucket"], key, len(body))


def save_processed_local(df_interactions: pd.DataFrame, df_items: pd.DataFrame) -> None:
    Path(PROCESSED_DIR).mkdir(parents=True, exist_ok=True)
    inter_path = f"{PROCESSED_DIR}/interactions.parquet"
    items_path = f"{PROCESSED_DIR}/items.parquet"
    df_interactions.to_parquet(inter_path, index=False)
    df_items.to_parquet(items_path, index=False)
    log.info("Локально: %s, %s", inter_path, items_path)


# ---------------------------------------------------------------------------
# Окно времени по умолчанию: предыдущий календарный час (для hourly DAG)
# ---------------------------------------------------------------------------
def default_hour_window() -> tuple[pd.Timestamp, pd.Timestamp]:
    now = cast(pd.Timestamp, pd.Timestamp.now().floor("h"))
    start = cast(pd.Timestamp, now - pd.Timedelta(hours=1))
    return start, now


def resolve_window(cfg: dict[str, Any]) -> tuple[pd.Timestamp, pd.Timestamp]:
    if cfg["window_start"] and cfg["window_end"]:
        return _parse_iso(cfg["window_start"]), _parse_iso(cfg["window_end"])
    return default_hour_window()


# ---------------------------------------------------------------------------
# Прод-пайплайн ClickHouse → Parquet → S3 (+ локальная копия опционально)
# ---------------------------------------------------------------------------
def run_clickhouse_pipeline(cfg: dict[str, Any], also_save_local: bool = True) -> None:
    start, end = resolve_window(cfg)
    log.info("Окно выгрузки: [%s, %s)", start, end)

    tmp = tempfile.mkdtemp(prefix="cleaned_ch_")
    try:
        if cfg.get("ch_stub"):
            log.info("Режим CLICKHOUSE_STUB — без подключения к кластеру")
            n = write_cleaned_batches_from_stub(start, end, tmp, BATCH_SIZE)
            raw_items = stub_fetch_items_dataframe()
        else:
            client = get_clickhouse_client(cfg)
            n = write_cleaned_batches_from_clickhouse(client, cfg, start, end, tmp)
            raw_items = fetch_items_dataframe(client, cfg)

        if n == 0:
            log.warning("Нет очищенных батчей — пустое окно или нет данных.")
        df_interactions = aggregate_interactions_from_parquet(os.path.join(tmp, "*.parquet"))

        df_items = clean_items_dataframe(raw_items)

        upload_parquet_to_s3(df_interactions, cfg, "interactions.parquet")
        upload_parquet_to_s3(df_items, cfg, "items.parquet")

        if also_save_local:
            save_processed_local(df_interactions, df_items)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Локальная отладка: CSV как раньше
# ---------------------------------------------------------------------------
def generate_raw_csv() -> None:
    """Минимальная заглушка для LOCAL_DEV (короткие данные)."""
    np.random.seed(42)
    today = datetime.now()
    item_ids = list(range(1, 21))

    def make_chunk(user_ids, days_range, n_bots=0, n_nulls=0):
        rows = []
        event_id_start = np.random.randint(100000, 999999)
        for i, uid in enumerate(user_ids):
            account_type = "b2b" if uid > 900 else "b2c"
            n_events = np.random.randint(15, 40) if account_type == "b2b" else np.random.randint(2, 20)
            for _ in range(n_events):
                days_ago = np.random.randint(*days_range)
                ts = today - timedelta(
                    days=days_ago,
                    hours=np.random.randint(0, 23),
                    minutes=np.random.randint(0, 59),
                )
                rows.append({
                    "event_id": event_id_start + i,
                    "user_id": uid,
                    "session_id": f"sess_{uid}_{np.random.randint(1000, 9999)}",
                    "item_id": int(np.random.choice(item_ids)),
                    "event_type": np.random.choice(["view", "like", "purchase"], p=[0.70, 0.20, 0.10]),
                    "event_timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "device": np.random.choice(["mobile", "desktop", "tablet"]),
                    "account_type": account_type,
                })
        for bot_id in range(9001, 9001 + n_bots):
            for _ in range(600):
                ts = today - timedelta(days=np.random.randint(0, 3), minutes=np.random.randint(0, 1440))
                rows.append({
                    "event_id": np.random.randint(100000, 999999),
                    "user_id": bot_id,
                    "session_id": f"sess_bot_{bot_id}",
                    "item_id": int(np.random.choice(item_ids)),
                    "event_type": "view",
                    "event_timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "device": "desktop",
                    "account_type": "b2c",
                })
        for _ in range(n_nulls):
            ts = today - timedelta(days=np.random.randint(0, 90))
            rows.append({
                "event_id": np.random.randint(100000, 999999),
                "user_id": None,
                "session_id": f"sess_anon_{np.random.randint(1000, 9999)}",
                "item_id": int(np.random.choice(item_ids)),
                "event_type": "view",
                "event_timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "device": np.random.choice(["mobile", "desktop"]),
                "account_type": None,
            })
        df = pd.DataFrame(rows)
        dupes = df.sample(max(1, len(df) // 20))
        return pd.concat([df, dupes], ignore_index=True).sample(frac=1).reset_index(drop=True)

    Path(RAW_DIR).mkdir(parents=True, exist_ok=True)
    parts = {
        "events_part1.csv": make_chunk(range(1, 71), days_range=(60, 120), n_bots=1, n_nulls=15),
        "events_part2.csv": make_chunk(range(51, 121), days_range=(30, 90), n_bots=1, n_nulls=10),
        "events_part3.csv": make_chunk(
            list(range(101, 161)) + list(range(901, 911)),
            days_range=(0, 60), n_nulls=20,
        ),
    }
    for filename, df_part in parts.items():
        df_part.to_csv(f"{RAW_DIR}/{filename}", index=False)
        log.info("[raw] %s: %d строк", filename, len(df_part))

    items_raw = [
        {"item_id": i, "category_name": "electronics", "description": "d", "tags": "t", "price": 1, "vendor_code": "x", "is_deleted": False}
        for i in range(1, 21)
    ]
    items_raw[-1]["is_deleted"] = True
    pd.DataFrame(items_raw).to_csv(f"{RAW_DIR}/items.csv", index=False)


def clean_csv_to_parquet_local() -> None:
    """Два прохода по CSV: боты по всем файлам, затем чистка чанками."""
    cutoff_date = cast(pd.Timestamp, pd.Timestamp.now() - pd.Timedelta(days=DAYS_LOOKBACK))
    csv_files = sorted(glob.glob(f"{RAW_DIR}/events_part*.csv"))
    if not csv_files:
        log.warning("Нет %s/events_part*.csv", RAW_DIR)
        return

    user_activity: dict = {}
    for filepath in csv_files:
        for chunk in pd.read_csv(filepath, chunksize=500):
            chunk = chunk.dropna(subset=["user_id"])
            for uid, count in chunk["user_id"].value_counts().items():
                user_activity[uid] = user_activity.get(uid, 0) + count

    bot_ids = {uid for uid, cnt in user_activity.items() if cnt > BOT_THRESHOLD}

    for f in glob.glob(f"{CLEANED_DIR}/*.parquet"):
        os.remove(f)
    Path(CLEANED_DIR).mkdir(parents=True, exist_ok=True)

    for filepath in csv_files:
        stem = Path(filepath).stem
        chunks = []
        for chunk in pd.read_csv(filepath, chunksize=500):
            c = clean_events_dataframe(chunk, bot_ids, cutoff_date)
            if c is not None and not c.empty:
                chunks.append(c)
        if chunks:
            out = f"{CLEANED_DIR}/{stem}_clean.parquet"
            pd.concat(chunks, ignore_index=True).to_parquet(out, index=False)
            log.info("  %s → %s", stem, out)


def run_local_csv_pipeline() -> None:
    for d in [RAW_DIR, CLEANED_DIR, PROCESSED_DIR]:
        Path(d).mkdir(parents=True, exist_ok=True)
    if not glob.glob(f"{RAW_DIR}/events_part*.csv"):
        generate_raw_csv()
    clean_csv_to_parquet_local()
    df_i = aggregate_interactions_from_parquet(f"{CLEANED_DIR}/*.parquet")
    df_items = pd.read_csv(f"{RAW_DIR}/items.csv")
    df_items = clean_items_dataframe(df_items)
    save_processed_local(df_i, df_items)
    log.info("Локальный режим готов. Далее: python pipeline.py")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="ClickHouse → Parquet → Object Storage")
    parser.add_argument("--local", action="store_true", help="CSV из data/raw, без ClickHouse")
    args = parser.parse_args()

    local = args.local or os.environ.get("LOCAL_DEV", "").lower() in ("1", "true", "yes")

    log.info("=== Data preparation start (local=%s) ===", local)

    if local:
        run_local_csv_pipeline()
        return

    cfg = load_config_from_env()
    run_clickhouse_pipeline(cfg, also_save_local=True)

    log.info("=== Data preparation done ===")
    log.info("Далее: python pipeline.py (или образ в K8s с теми же Parquet в бакете / смонтированном томе)")


if __name__ == "__main__":
    main()
