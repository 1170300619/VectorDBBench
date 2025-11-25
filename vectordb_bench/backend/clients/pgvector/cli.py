import os
from typing import Annotated, Unpack

import click
from pydantic import SecretStr

from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import MetricType

from ....cli.cli import (
    CommonTypedDict,
    HNSWFlavor1,
    IVFFlatTypedDict,
    cli,
    click_parameter_decorators_from_typed_dict,
    get_custom_case_config,
    run,
)


def set_default_quantized_fetch_limit(ctx: any, param: any, value: any):  # noqa: ARG001
    if ctx.params.get("reranking") and value is None:
        # ef_search is the default value for quantized_fetch_limit as it's bound by ef_search.
        # 100 is default value for quantized_fetch_limit for IVFFlat.
        return ctx.params["ef_search"] if ctx.command.name == "pgvectorhnsw" else 100
    return value


class PgVectorTypedDict(CommonTypedDict):
    user_name: Annotated[
        str,
        click.option("--user-name", type=str, help="Db username", required=True),
    ]
    password: Annotated[
        str,
        click.option(
            "--password",
            type=str,
            help="Postgres database password",
            default=lambda: os.environ.get("POSTGRES_PASSWORD", ""),
            show_default="$POSTGRES_PASSWORD",
        ),
    ]

    host: Annotated[str, click.option("--host", type=str, help="CN host (for index creation)", required=True)]
    port: Annotated[
        int,
        click.option(
            "--port",
            type=int,
            help="CN port (for index creation)",
            default=5432,
            show_default=True,
            required=False,
        ),
    ]
    host_dn: Annotated[
        str | None,
        click.option(
            "--host-dn",
            type=str,
            help="DN host (for search, optional, defaults to CN host)",
            required=False,
        ),
    ]
    port_dn: Annotated[
        int | None,
        click.option(
            "--port-dn",
            type=int,
            help="DN port (for search, optional, defaults to CN port)",
            required=False,
        ),
    ]
    db_name: Annotated[str, click.option("--db-name", type=str, help="Db name", required=True)]
    rename_table_with_index: Annotated[
        bool,
        click.option(
            "--rename-table-with-index",
            type=bool,
            is_flag=True,
            help="Rename table and index with index type suffix after creation (for testing multiple indexes without rebuilding)",
            required=False,
            default=False,
        ),
    ]
    maintenance_work_mem: Annotated[
        str | None,
        click.option(
            "--maintenance-work-mem",
            type=str,
            help="Sets the maximum memory to be used for maintenance operations (index creation). "
            "Can be entered as string with unit like '64GB' or as an integer number of KB."
            "This will set the parameters: max_parallel_maintenance_workers,"
            " max_parallel_workers & table(parallel_workers)",
            required=False,
        ),
    ]
    max_parallel_workers: Annotated[
        int | None,
        click.option(
            "--max-parallel-workers",
            type=int,
            help="Sets the maximum number of parallel processes per maintenance operation (index creation)",
            required=False,
        ),
    ]
    quantization_type: Annotated[
        str | None,
        click.option(
            "--quantization-type",
            type=click.Choice(["none", "bit", "halfvec"]),
            help="quantization type for vectors (in index)",
            required=False,
        ),
    ]
    table_quantization_type: Annotated[
        str | None,
        click.option(
            "--table-quantization-type",
            type=click.Choice(["none", "bit", "halfvec"]),
            help="quantization type for vectors (in table). "
            "If equal to bit, the parameter quantization_type will be set to bit too.",
            required=False,
        ),
    ]
    reranking: Annotated[
        bool | None,
        click.option(
            "--reranking/--skip-reranking",
            type=bool,
            help="Enable reranking for HNSW search for binary quantization",
            default=False,
        ),
    ]
    reranking_metric: Annotated[
        str | None,
        click.option(
            "--reranking-metric",
            type=click.Choice(
                [metric.value for metric in MetricType if metric.value not in ["HAMMING", "JACCARD"]],
            ),
            help="Distance metric for reranking",
            default="COSINE",
            show_default=True,
        ),
    ]
    quantized_fetch_limit: Annotated[
        int | None,
        click.option(
            "--quantized-fetch-limit",
            type=int,
            help="Limit of fetching quantized vector ranked by distance for reranking \
                -- bound by ef_search",
            required=False,
            callback=set_default_quantized_fetch_limit,
        ),
    ]


class PgVectorIVFFlatTypedDict(PgVectorTypedDict, IVFFlatTypedDict): ...


@cli.command()
@click_parameter_decorators_from_typed_dict(PgVectorIVFFlatTypedDict)
def PgVectorIVFFlat(
    **parameters: Unpack[PgVectorIVFFlatTypedDict],
):
    from .config import PgVectorConfig, PgVectorIVFFlatConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.PgVector,
        db_config=PgVectorConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            host_dn=parameters.get("host_dn"),
            port_dn=parameters.get("port_dn"),
            db_name=parameters["db_name"],
            rename_table_with_index=parameters.get("rename_table_with_index", False),
        ),
        db_case_config=PgVectorIVFFlatConfig(
            metric_type=None,
            lists=parameters["lists"],
            probes=parameters["probes"],
            quantization_type=parameters["quantization_type"],
            table_quantization_type=parameters["table_quantization_type"],
            reranking=parameters["reranking"],
            reranking_metric=parameters["reranking_metric"],
            quantized_fetch_limit=parameters["quantized_fetch_limit"],
        ),
        **parameters,
    )


class PgVectorHNSWTypedDict(PgVectorTypedDict, HNSWFlavor1): ...


@cli.command()
@click_parameter_decorators_from_typed_dict(PgVectorHNSWTypedDict)
def PgVectorHNSW(
    **parameters: Unpack[PgVectorHNSWTypedDict],
):
    from .config import PgVectorConfig, PgVectorHNSWConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.PgVector,
        db_config=PgVectorConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            host_dn=parameters.get("host_dn"),
            port_dn=parameters.get("port_dn"),
            db_name=parameters["db_name"],
            rename_table_with_index=parameters.get("rename_table_with_index", False),
        ),
        db_case_config=PgVectorHNSWConfig(
            m=parameters["m"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            maintenance_work_mem=parameters["maintenance_work_mem"],
            max_parallel_workers=parameters["max_parallel_workers"],
            quantization_type=parameters["quantization_type"],
            table_quantization_type=parameters["table_quantization_type"],
            reranking=parameters["reranking"],
            reranking_metric=parameters["reranking_metric"],
            quantized_fetch_limit=parameters["quantized_fetch_limit"],
        ),
        **parameters,
    )


# ========== HNSW with Scalar Quantization ==========
class PgVectorHNSWSQTypedDict(PgVectorTypedDict, HNSWFlavor1): ...


@cli.command()
@click_parameter_decorators_from_typed_dict(PgVectorHNSWSQTypedDict)
def PgVectorHNSWSQ(
    **parameters: Unpack[PgVectorHNSWSQTypedDict],
):
    from .config import PgVectorConfig, PgVectorHNSWSQConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.PgVector,
        db_config=PgVectorConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            host_dn=parameters.get("host_dn"),
            port_dn=parameters.get("port_dn"),
            db_name=parameters["db_name"],
            rename_table_with_index=parameters.get("rename_table_with_index", False),
        ),
        db_case_config=PgVectorHNSWSQConfig(
            m=parameters["m"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            maintenance_work_mem=parameters["maintenance_work_mem"],
            max_parallel_workers=parameters["max_parallel_workers"],
            quantization_type=parameters["quantization_type"],
            table_quantization_type=parameters["table_quantization_type"],
            reranking=parameters["reranking"],
            reranking_metric=parameters["reranking_metric"],
            quantized_fetch_limit=parameters["quantized_fetch_limit"],
        ),
        **parameters,
    )


# ========== HNSW with Product Quantization ==========
class PgVectorHNSWPQTypedDict(PgVectorTypedDict, HNSWFlavor1):
    pq_m: Annotated[
        int | None,
        click.option("--pq-m", type=int, help="PQ parameter: number of sub-vectors", required=False),
    ]
    pq_nbits: Annotated[
        int | None,
        click.option("--pq-nbits", type=int, help="PQ parameter: number of bits per sub-vector", required=False),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(PgVectorHNSWPQTypedDict)
def PgVectorHNSWPQ(
    **parameters: Unpack[PgVectorHNSWPQTypedDict],
):
    from .config import PgVectorConfig, PgVectorHNSWPQConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.PgVector,
        db_config=PgVectorConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            host_dn=parameters.get("host_dn"),
            port_dn=parameters.get("port_dn"),
            db_name=parameters["db_name"],
            rename_table_with_index=parameters.get("rename_table_with_index", False),
        ),
        db_case_config=PgVectorHNSWPQConfig(
            m=parameters["m"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            pq_m=parameters.get("pq_m"),
            pq_nbits=parameters.get("pq_nbits"),
            maintenance_work_mem=parameters["maintenance_work_mem"],
            max_parallel_workers=parameters["max_parallel_workers"],
            quantization_type=parameters["quantization_type"],
            table_quantization_type=parameters["table_quantization_type"],
            reranking=parameters["reranking"],
            reranking_metric=parameters["reranking_metric"],
            quantized_fetch_limit=parameters["quantized_fetch_limit"],
        ),
        **parameters,
    )


# ========== IVF with Product Quantization ==========
class PgVectorIVFPQTypedDict(PgVectorTypedDict, IVFFlatTypedDict):
    m: Annotated[
        int | None,
        click.option("--m", type=int, help="PQ parameter: number of sub-vectors for product quantization", required=False),
    ]
    nbits: Annotated[
        int | None,
        click.option("--nbits", type=int, help="PQ parameter: number of bits per sub-vector", required=False),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(PgVectorIVFPQTypedDict)
def PgVectorIVFFlatPQ(
    **parameters: Unpack[PgVectorIVFPQTypedDict],
):
    from .config import PgVectorConfig, PgVectorIVFPQConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.PgVector,
        db_config=PgVectorConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            host_dn=parameters.get("host_dn"),
            port_dn=parameters.get("port_dn"),
            db_name=parameters["db_name"],
            rename_table_with_index=parameters.get("rename_table_with_index", False),
        ),
        db_case_config=PgVectorIVFPQConfig(
            metric_type=None,
            lists=parameters["lists"],
            probes=parameters["probes"],
            m=parameters.get("m"),
            nbits=parameters.get("nbits"),
            quantization_type=parameters["quantization_type"],
            table_quantization_type=parameters["table_quantization_type"],
            reranking=parameters["reranking"],
            reranking_metric=parameters["reranking_metric"],
            quantized_fetch_limit=parameters["quantized_fetch_limit"],
        ),
        **parameters,
    )


# ========== IVF with Scalar Quantization ==========
class PgVectorIVFSQTypedDict(PgVectorTypedDict, IVFFlatTypedDict): ...


@cli.command()
@click_parameter_decorators_from_typed_dict(PgVectorIVFSQTypedDict)
def PgVectorIVFSQ(
    **parameters: Unpack[PgVectorIVFSQTypedDict],
):
    from .config import PgVectorConfig, PgVectorIVFSQConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.PgVector,
        db_config=PgVectorConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            host_dn=parameters.get("host_dn"),
            port_dn=parameters.get("port_dn"),
            db_name=parameters["db_name"],
            rename_table_with_index=parameters.get("rename_table_with_index", False),
        ),
        db_case_config=PgVectorIVFSQConfig(
            metric_type=None,
            lists=parameters["lists"],
            probes=parameters["probes"],
            quantization_type=parameters["quantization_type"],
            table_quantization_type=parameters["table_quantization_type"],
            reranking=parameters["reranking"],
            reranking_metric=parameters["reranking_metric"],
            quantized_fetch_limit=parameters["quantized_fetch_limit"],
        ),
        **parameters,
    )


# ========== IVF with HNSW ==========
class PgVectorIVFHNSWTypedDict(PgVectorTypedDict, IVFFlatTypedDict, HNSWFlavor1): ...


@cli.command()
@click_parameter_decorators_from_typed_dict(PgVectorIVFHNSWTypedDict)
def PgVectorIVFHNSW(
    **parameters: Unpack[PgVectorIVFHNSWTypedDict],
):
    from .config import PgVectorConfig, PgVectorIVFHNSWConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.PgVector,
        db_config=PgVectorConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            host_dn=parameters.get("host_dn"),
            port_dn=parameters.get("port_dn"),
            db_name=parameters["db_name"],
            rename_table_with_index=parameters.get("rename_table_with_index", False),
        ),
        db_case_config=PgVectorIVFHNSWConfig(
            metric_type=None,
            lists=parameters["lists"],
            probes=parameters["probes"],
            m=parameters["m"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            quantization_type=parameters["quantization_type"],
            table_quantization_type=parameters["table_quantization_type"],
            reranking=parameters["reranking"],
            reranking_metric=parameters["reranking_metric"],
            quantized_fetch_limit=parameters["quantized_fetch_limit"],
        ),
        **parameters,
    )


# ========== IVF with HNSW and Product Quantization ==========
class PgVectorIVFHNSWPQTypedDict(PgVectorTypedDict, IVFFlatTypedDict, HNSWFlavor1):
    pq_m: Annotated[
        int | None,
        click.option("--pq-m", type=int, help="PQ parameter: number of sub-vectors for product quantization", required=False),
    ]
    nbits: Annotated[
        int | None,
        click.option("--nbits", type=int, help="PQ parameter: number of bits per sub-vector", required=False),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(PgVectorIVFHNSWPQTypedDict)
def PgVectorIVFHNSWPQ(
    **parameters: Unpack[PgVectorIVFHNSWPQTypedDict],
):
    from .config import PgVectorConfig, PgVectorIVFHNSWPQConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.PgVector,
        db_config=PgVectorConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            host_dn=parameters.get("host_dn"),
            port_dn=parameters.get("port_dn"),
            db_name=parameters["db_name"],
            rename_table_with_index=parameters.get("rename_table_with_index", False),
        ),
        db_case_config=PgVectorIVFHNSWPQConfig(
            metric_type=None,
            lists=parameters["lists"],
            probes=parameters["probes"],
            m=parameters["m"],
            ef_construction=parameters["ef_construction"],
            ef_search=parameters["ef_search"],
            pq_m=parameters.get("pq_m"),
            nbits=parameters.get("nbits"),
            quantization_type=parameters["quantization_type"],
            table_quantization_type=parameters["table_quantization_type"],
            reranking=parameters["reranking"],
            reranking_metric=parameters["reranking_metric"],
            quantized_fetch_limit=parameters["quantized_fetch_limit"],
        ),
        **parameters,
    )


# ========== IVF with Fast Product Quantization ==========
class PgVectorIVFFastPQTypedDict(PgVectorTypedDict, IVFFlatTypedDict):
    m: Annotated[
        int | None,
        click.option("--m", type=int, help="PQ parameter: number of sub-vectors for product quantization", required=False),
    ]
    nbits: Annotated[
        int | None,
        click.option("--nbits", type=int, help="PQ parameter: number of bits per sub-vector", required=False),
    ]
    scann_enable: Annotated[
        str | None,
        click.option("--scann-enable", type=str, help="Enable SCANN optimization (on or off)", required=False),
    ]
    scann_multiplier: Annotated[
        int | None,
        click.option("--scann-multiplier", type=int, help="SCANN multiplier for search", required=False),
    ]


@cli.command()
@click_parameter_decorators_from_typed_dict(PgVectorIVFFastPQTypedDict)
def PgVectorIVFFastPQ(
    **parameters: Unpack[PgVectorIVFFastPQTypedDict],
):
    from .config import PgVectorConfig, PgVectorIVFFastPQConfig

    parameters["custom_case"] = get_custom_case_config(parameters)
    run(
        db=DB.PgVector,
        db_config=PgVectorConfig(
            db_label=parameters["db_label"],
            user_name=SecretStr(parameters["user_name"]),
            password=SecretStr(parameters["password"]),
            host=parameters["host"],
            port=parameters["port"],
            host_dn=parameters.get("host_dn"),
            port_dn=parameters.get("port_dn"),
            db_name=parameters["db_name"],
            rename_table_with_index=parameters.get("rename_table_with_index", False),
        ),
        db_case_config=PgVectorIVFFastPQConfig(
            metric_type=None,
            lists=parameters["lists"],
            probes=parameters["probes"],
            m=parameters.get("m"),
            nbits=parameters.get("nbits"),
            scann_enable=parameters.get("scann_enable"),
            scann_multiplier=parameters.get("scann_multiplier"),
            quantization_type=parameters["quantization_type"],
            table_quantization_type=parameters["table_quantization_type"],
            reranking=parameters["reranking"],
            reranking_metric=parameters["reranking_metric"],
            quantized_fetch_limit=parameters["quantized_fetch_limit"],
        ),
        **parameters,
    )
