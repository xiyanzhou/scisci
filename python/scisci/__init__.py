"""``scisci``: Science of Science metrics and sparse citation-network analysis.

Computes publication, novelty, author, team, venue, credit, and network metrics directly
on tabular files (Parquet, CSV, TSV, Arrow IPC/Feather, NDJSON/JSONL, globs, directories)
or in-memory Polars, PyArrow, and pandas tables with explicit column names, with optional
file output via ``output=``.
"""

from __future__ import annotations

import types
from typing import Any

from scisci import author, filters, io, metrics, networks, paper, schema, team
from scisci import novelty as _novelty_mod
from scisci.author import (
    CareerTopicsResult,
    HotStreakResult,
    author_impact,
    author_profile,
    career_hits,
    career_pivot,
    career_topics,
    hotstreak,
)
from scisci.dataset import Dataset, TableSpec
from scisci.filters import (
    Filter,
    doc_type,
    expr,
    field,
    isin,
    language,
    source,
    valid_abstract,
    year,
)
from scisci.io.tabular import (
    ColSpec,
    OutputPath,
    TableInput,
    read_table,
    scan_table,
    write_table,
)
from scisci.networks import (
    ClusteringMeta,
    ComponentsMeta,
    ConvergenceMeta,
    KCoreMeta,
    LouvainMeta,
    backbone,
    bipartite_proj,
    centrality,
    citation_net,
    clustering,
    coauthor_net,
    cocitation_net,
    cociting_net,
    communities,
    components,
    k_core,
    structural_holes,
    trajectory_net,
)
from scisci.novelty import (
    field_flows,
    interdisciplinarity,
    ref_distance,
)
from scisci.novelty import (
    novelty as _novelty_fn,
)
from scisci.paper import (
    citation_impact,
    depth_breadth,
    disruption,
    netnormcite,
    rcr,
    ref_age,
    sleeping_beauty,
    wsb_impact,
)
from scisci.schema import (
    CANONICAL_SCHEMAS,
    Cols,
    ColumnMapping,
    SchemaValidationError,
    TableName,
    TableSchema,
    get_table_schema,
    validate_table,
)
from scisci.team import (
    chaperone,
    credit,
    group_impact,
    journal_metrics,
    team_age,
    team_freshness,
    team_geo,
)


class _NoveltyNamespace(types.ModuleType):
    """Callable module proxy so ``scisci.novelty(...)`` and ``scisci.novelty.<fn>`` both work."""

    novelty = staticmethod(_novelty_fn)
    interdisciplinarity = staticmethod(interdisciplinarity)
    field_flows = staticmethod(field_flows)
    ref_distance = staticmethod(ref_distance)

    def __init__(self, module: types.ModuleType) -> None:
        super().__init__(module.__name__, _novelty_fn.__doc__)
        self._module = module
        self.__wrapped__ = _novelty_fn
        self.__all__ = getattr(module, "__all__", [])
        self.__file__ = getattr(module, "__file__", None)
        self.__package__ = getattr(module, "__package__", None)
        self.__spec__ = getattr(module, "__spec__", None)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return _novelty_fn(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)


novelty = _NoveltyNamespace(_novelty_mod)

__version__ = "0.2.0"

__all__ = [
    "CANONICAL_SCHEMAS",
    "CareerTopicsResult",
    "ClusteringMeta",
    "ColSpec",
    "Cols",
    "ColumnMapping",
    "ComponentsMeta",
    "ConvergenceMeta",
    "Dataset",
    "Filter",
    "HotStreakResult",
    "KCoreMeta",
    "LouvainMeta",
    "OutputPath",
    "SchemaValidationError",
    "TableInput",
    "TableName",
    "TableSchema",
    "TableSpec",
    "__version__",
    "author",
    "author_impact",
    "author_profile",
    "backbone",
    "bipartite_proj",
    "career_hits",
    "career_pivot",
    "career_topics",
    "centrality",
    "chaperone",
    "citation_impact",
    "citation_net",
    "clustering",
    "coauthor_net",
    "cocitation_net",
    "cociting_net",
    "communities",
    "components",
    "credit",
    "depth_breadth",
    "disruption",
    "doc_type",
    "expr",
    "field",
    "field_flows",
    "filters",
    "get_table_schema",
    "group_impact",
    "hotstreak",
    "interdisciplinarity",
    "io",
    "isin",
    "journal_metrics",
    "k_core",
    "language",
    "metrics",
    "netnormcite",
    "networks",
    "novelty",
    "paper",
    "rcr",
    "read_table",
    "ref_age",
    "ref_distance",
    "scan_table",
    "schema",
    "sleeping_beauty",
    "source",
    "structural_holes",
    "team",
    "team_age",
    "team_freshness",
    "team_geo",
    "trajectory_net",
    "valid_abstract",
    "validate_table",
    "write_table",
    "wsb_impact",
    "year",
]
