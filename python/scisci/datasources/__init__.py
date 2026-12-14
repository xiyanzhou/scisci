"""Equal-peer lazy Polars datasource adapters for `scisci`.

All six supported datasources — :class:`SciSciNetV2`, :class:`OpenAlex`,
:class:`SemanticScholar`, :class:`PubMed`, :class:`WOS`, and :class:`CustomDataset`
— inherit from :class:`BibDatabase` and project lazily into the unified
:mod:`scisci.schema` contract with streaming execution and global filter pushdown.
"""

from __future__ import annotations

from scisci.datasources.base import BibDatabase
from scisci.datasources.custom import CustomDataset, TableSpec
from scisci.datasources.openalex import OpenAlex
from scisci.datasources.pubmed import PubMed
from scisci.datasources.sciscinet_v2 import SciSciNetV2
from scisci.datasources.semantic_scholar import SemanticScholar
from scisci.datasources.wos import WOS

__all__ = [
    "WOS",
    "BibDatabase",
    "CustomDataset",
    "OpenAlex",
    "PubMed",
    "SciSciNetV2",
    "SemanticScholar",
    "TableSpec",
]
