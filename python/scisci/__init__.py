"""``scisci``: High-performance Science of Science, informetrics, and bibliometric network analysis.

Computes publication, novelty, author, team, venue, credit, and network metrics directly
on tabular files (Parquet, CSV, TSV, Arrow IPC/Feather, NDJSON/JSONL, globs, directories)
or in-memory Polars, PyArrow, and pandas tables with explicit column names, with optional
file output via ``output=``.
"""

from __future__ import annotations

import types
from typing import Any

from scisci import author, io, networks, paper, schema, team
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
from scisci.schema import Cols, SchemaValidationError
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

__version__ = "0.3.2"

__all__ = [
    "CareerTopicsResult",
    "ClusteringMeta",
    "ColSpec",
    "Cols",
    "ComponentsMeta",
    "ConvergenceMeta",
    "HotStreakResult",
    "KCoreMeta",
    "LouvainMeta",
    "OutputPath",
    "SchemaValidationError",
    "TableInput",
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
    "field_flows",
    "group_impact",
    "hotstreak",
    "interdisciplinarity",
    "io",
    "journal_metrics",
    "k_core",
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
    "structural_holes",
    "team",
    "team_age",
    "team_freshness",
    "team_geo",
    "trajectory_net",
    "write_table",
    "wsb_impact",
]
