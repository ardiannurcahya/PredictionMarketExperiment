"""Dataset export utilities"""

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from typing import Optional

import structlog

logger = structlog.get_logger()


def export_to_parquet(
    df: pd.DataFrame,
    output_path: str,
    partition_cols: Optional[list[str]] = None,
    compression: str = "snappy",
) -> Path:
    """Export DataFrame to Parquet format"""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    table = pa.Table.from_pandas(df)

    pq.write_table(
        table,
        output,
        compression=compression,
        use_dictionary=True,
        write_statistics=True,
    )

    logger.info("Exported to Parquet", path=str(output), rows=len(df))
    return output


def export_to_feather(
    df: pd.DataFrame,
    output_path: str,
    compression: str = "zstd",
) -> Path:
    """Export DataFrame to Feather format"""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    df.to_feather(output, compression=compression)

    logger.info("Exported to Feather", path=str(output), rows=len(df))
    return output


def load_from_parquet(input_path: str, columns: Optional[list[str]] = None) -> pd.DataFrame:
    """Load DataFrame from Parquet format"""
    return pd.read_parquet(input_path, columns=columns)


def load_from_feather(input_path: str, columns: Optional[list[str]] = None) -> pd.DataFrame:
    """Load DataFrame from Feather format"""
    return pd.read_feather(input_path, columns=columns)


def export_dataset(
    df: pd.DataFrame,
    output_dir: str,
    name: str,
    format: str = "parquet",
    partition_by: Optional[str] = None,
) -> list[Path]:
    """Export dataset in specified format"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = []

    if partition_by:
        for partition_value, group in df.groupby(partition_by):
            partition_dir = output_dir / f"{partition_by}={partition_value}"
            partition_dir.mkdir(parents=True, exist_ok=True)

            output_path = partition_dir / f"{name}.{format}"
            if format == "parquet":
                export_to_parquet(group, str(output_path))
            else:
                export_to_feather(group, str(output_path))

            outputs.append(output_path)
    else:
        output_path = output_dir / f"{name}.{format}"
        if format == "parquet":
            export_to_parquet(df, str(output_path))
        else:
            export_to_feather(df, str(output_path))

        outputs.append(output_path)

    return outputs
