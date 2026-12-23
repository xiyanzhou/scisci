"""Unit tests for ``scisci.schema`` constants, public exports, and doc signature parity."""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

import scisci
from scisci import _core
from scisci.schema import Cols, SchemaValidationError

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_balanced_sig(text: str, prefix: str, start_pos: int = 0) -> str | None:
    idx = text.find(prefix, start_pos)
    if idx == -1:
        return None
    start = idx + len(prefix)
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
        i += 1
    return text[start : i - 1]


def _parse_sig_params(sig_str: str) -> tuple[list[str], list[str], dict[str, str]]:
    fn_node = ast.parse(f"def _f({sig_str.strip().rstrip(',')}): pass").body[0]
    assert isinstance(fn_node, ast.FunctionDef)
    pos = [a.arg for a in fn_node.args.posonlyargs + fn_node.args.args]
    kw = [a.arg for a in fn_node.args.kwonlyargs]
    defaults: dict[str, str] = {}
    for arg, default in zip(
        pos[len(pos) - len(fn_node.args.defaults) :], fn_node.args.defaults, strict=True
    ):
        defaults[arg] = ast.unparse(default)
    for arg, default in zip(kw, fn_node.args.kw_defaults, strict=True):
        if default is not None:
            defaults[arg] = ast.unparse(default)
    return pos, kw, defaults


class TestPublicExports(unittest.TestCase):
    """Verify top-level ``scisci`` exposes only the clean public API."""

    def test_top_level_exports(self) -> None:
        self.assertEqual(scisci.__version__, "1.1.0")
        self.assertEqual(scisci.__version__, _core.version())
        for attr in (
            "paper",
            "novelty",
            "author",
            "team",
            "networks",
            "io",
            "schema",
            "Cols",
            "SchemaValidationError",
            "ColSpec",
            "OutputPath",
            "TableInput",
            "read_table",
            "scan_table",
            "write_table",
        ):
            self.assertTrue(hasattr(scisci, attr), f"scisci missing export '{attr}'")

        for removed in (
            "Dataset",
            "TableSpec",
            "Filter",
            "filters",
            "metrics",
            "ColumnMapping",
            "CANONICAL_SCHEMAS",
            "TableName",
            "DATASOURCE_NAMES",
        ):
            self.assertFalse(hasattr(scisci, removed), f"scisci should not export '{removed}'")

        for removed_io in (
            "normalize_doi",
            "normalize_doi_expr",
            "reconstruct_abstract_inverted_index",
            "reconstruct_abstract_expr",
        ):
            self.assertFalse(
                hasattr(scisci.io, removed_io),
                f"scisci.io should not export '{removed_io}'",
            )

    def test_cold_start_does_not_import_pyarrow(self) -> None:
        env = os.environ.copy()
        py_src = str(_REPO_ROOT / "python")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{py_src}{os.pathsep}{existing}" if existing else py_src
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, scisci; assert 'pyarrow' not in sys.modules, list(sys.modules)",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")

    def test_doc_signature_sync(self) -> None:
        ref_path = _REPO_ROOT / "docs" / "reference.md"
        llms_path = _REPO_ROOT / "llms.txt"
        llms_full_path = _REPO_ROOT / "llms-full.txt"
        if not (ref_path.exists() and llms_path.exists() and llms_full_path.exists()):
            self.skipTest("Documentation files not present outside repository checkout")

        ref_md = ref_path.read_text(encoding="utf-8")
        llms_txt = llms_path.read_text(encoding="utf-8")
        llms_full = llms_full_path.read_text(encoding="utf-8")
        ref_body_pos = ref_md.find("## `scisci.paper`")
        llms_full_ref_pos = llms_full.find("## Reference")

        namespaces: list[tuple[str, Any, tuple[str, ...]]] = [
            (
                "paper",
                scisci.paper,
                (
                    "disruption",
                    "citation_impact",
                    "rcr",
                    "depth_breadth",
                    "netnormcite",
                    "sleeping_beauty",
                    "wsb_impact",
                    "ref_age",
                ),
            ),
            (
                "novelty",
                scisci.novelty._module,
                ("novelty", "interdisciplinarity", "field_flows", "ref_distance"),
            ),
            (
                "author",
                scisci.author,
                (
                    "author_impact",
                    "author_profile",
                    "career_hits",
                    "hotstreak",
                    "career_pivot",
                    "career_topics",
                ),
            ),
            (
                "team",
                scisci.team,
                (
                    "team_freshness",
                    "team_age",
                    "chaperone",
                    "team_geo",
                    "credit",
                    "journal_metrics",
                    "group_impact",
                ),
            ),
            (
                "networks",
                scisci.networks,
                (
                    "citation_net",
                    "coauthor_net",
                    "cocitation_net",
                    "cociting_net",
                    "bipartite_proj",
                    "trajectory_net",
                    "backbone",
                    "centrality",
                    "communities",
                    "k_core",
                    "components",
                    "clustering",
                    "structural_holes",
                ),
            ),
            ("io", scisci.io, ("scan_table", "read_table", "write_table")),
        ]

        for ns, mod, fn_names in namespaces:
            for fn_name in fn_names:
                sig = inspect.signature(getattr(mod, fn_name))
                rt_pos = [
                    p.name
                    for p in sig.parameters.values()
                    if p.kind
                    in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]
                rt_kw = [
                    p.name
                    for p in sig.parameters.values()
                    if p.kind == inspect.Parameter.KEYWORD_ONLY
                ]
                rt_def = {
                    p.name: p.default
                    for p in sig.parameters.values()
                    if p.default is not inspect.Parameter.empty
                }

                targets = [
                    ("llms.txt", llms_txt, f"- `{fn_name}(", 0),
                    ("llms-full.txt (sig)", llms_full, f"- `{fn_name}(", 0),
                ]
                if ns != "io":
                    targets.extend(
                        [
                            ("docs/reference.md", ref_md, f"scisci.{fn_name}(", ref_body_pos),
                            (
                                "llms-full.txt (ref)",
                                llms_full,
                                f"scisci.{fn_name}(",
                                llms_full_ref_pos,
                            ),
                        ]
                    )

                for label, text, prefix, start_pos in targets:
                    raw = _extract_balanced_sig(text, prefix, start_pos)
                    self.assertIsNotNone(raw, f"Missing {ns}.{fn_name} in {label}")
                    assert raw is not None
                    dpos, dkw, ddef = _parse_sig_params(raw)
                    self.assertEqual(
                        (dpos, dkw),
                        (rt_pos, rt_kw),
                        f"Parameter mismatch for {ns}.{fn_name} in {label}",
                    )
                    for param_name, rt_val in rt_def.items():
                        self.assertIn(
                            param_name,
                            ddef,
                            f"Missing default for {ns}.{fn_name}.{param_name} in {label}",
                        )
                        if ddef[param_name] == "math.e":
                            continue
                        self.assertEqual(
                            ast.literal_eval(ddef[param_name]),
                            rt_val,
                            f"Default mismatch for {ns}.{fn_name}.{param_name} in {label}",
                        )


class TestSchemaConstants(unittest.TestCase):
    """Verify ``Cols`` defaults and ``SchemaValidationError`` inheritance."""

    def test_default_column_names(self) -> None:
        self.assertEqual(Cols.PAPER_ID, "paper_id")
        self.assertEqual(Cols.CITING_PAPER_ID, "citing_paper_id")
        self.assertEqual(Cols.CITED_PAPER_ID, "cited_paper_id")
        self.assertEqual(Cols.AUTHOR_ID, "author_id")
        self.assertEqual(Cols.FIELD_ID, "field_id")
        self.assertEqual(Cols.SOURCE_ID, "source_id")
        self.assertEqual(Cols.AFFILIATION_ID, "affiliation_id")
        self.assertEqual(Cols.YEAR, "year")
        self.assertEqual(Cols.EMBEDDING, "embedding")

    def test_schema_validation_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SchemaValidationError, ValueError))


if __name__ == "__main__":
    unittest.main()
