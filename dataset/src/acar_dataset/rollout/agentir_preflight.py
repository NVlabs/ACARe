# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the AgentIR source selected by PYTHONPATH without loading ML dependencies."""

import ast
from importlib.machinery import PathFinder
import sys


def _class_source(module_name: str, class_name: str) -> tuple[ast.Module, ast.ClassDef]:
    # Resolve each package without executing its __init__.py (which imports models).
    search_path = sys.path
    parts = module_name.split(".")
    for index in range(len(parts)):
        name = ".".join(parts[: index + 1])
        spec = PathFinder.find_spec(name, search_path)
        if spec is None:
            raise ImportError(f"Cannot find {name} on the Python import path")
        if index < len(parts) - 1:
            search_path = spec.submodule_search_locations
            if search_path is None:
                raise ImportError(f"{name} is not an AgentIR package")
    if spec.loader is None or not hasattr(spec.loader, "get_source"):
        raise ImportError(f"Cannot inspect source for {module_name}")
    source = spec.loader.get_source(module_name)
    if source is None:
        raise ImportError(f"No Python source available for {module_name}")
    tree = ast.parse(source, filename=spec.origin or module_name)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return tree, node
    raise ImportError(f"{module_name} does not define {class_name}")


def _method(owner: ast.ClassDef, name: str) -> ast.AST:
    for node in owner.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise ImportError(f"{owner.name} does not define {name}")


def _contains(tree: ast.AST, statement: str) -> bool:
    expected = ast.dump(ast.parse(statement).body[0])
    return any(ast.dump(node) == expected for node in ast.walk(tree))


def preflight_agentir() -> None:
    """Reject missing rollout adaptations; do not patch files or require a Git SHA.

    This checks the known source constructs for locking and ranking propagation,
    ignoring comments and formatting. It is not a GPU or retrieval-quality test.
    """
    try:
        faiss_module, faiss = _class_source(
            "searcher.searchers.faiss_searcher", "FaissSearcher"
        )
        _, base = _class_source("searcher.searchers.base", "BaseSearcher")
        _, handler = _class_source(
            "evaluation.search_agent.tools.tool_search", "SearchToolHandler"
        )
        _, outputs = _class_source(
            "evaluation.search_agent.tools.types", "RerankerOutputs"
        )
        search = _method(base, "search")
        handle = _method(handler, "handle_single")
        checks = {
            # Require the direct module-level import used by the known lock constructor.
            "FAISS threading import": any(
                isinstance(node, ast.Import)
                and any(
                    alias.name == "threading" and alias.asname in (None, "threading")
                    for alias in node.names
                )
                for node in faiss_module.body
            ),
            "FAISS index lock initialization": _contains(
                _method(faiss, "_init_searcher"), "self.index_lock = threading.Lock()"
            ),
            "locked FAISS search": _contains(
                _method(faiss, "_retrieve"),
                "with self.index_lock:\n    all_scores, psg_indices = self.retriever.search(q_reps, k)",
            ),
            "retrieved_docids capture": _contains(
                search,
                'retrieved_docids = [r.get("docid") for r in results if "docid" in r]',
            ),
            "retrieved_docids search result": any(
                isinstance(node, ast.Dict)
                and any(
                    isinstance(key, ast.Constant)
                    and key.value == "retrieved_docids"
                    and isinstance(value, ast.Name)
                    and value.id == "retrieved_docids"
                    for key, value in zip(node.keys, node.values)
                )
                for node in ast.walk(search)
            ),
            "retrieved_docids turn field": any(
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "retrieved_docids"
                for node in outputs.body
            ),
            "retrieved_docids turn handoff": any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "RerankerOutputs"
                and any(
                    keyword.arg == "retrieved_docids"
                    and ast.dump(keyword.value)
                    == ast.dump(
                        ast.parse(
                            'search_result.get("retrieved_docids")', mode="eval"
                        ).body
                    )
                    for keyword in node.keywords
                )
                for node in ast.walk(handle)
            ),
        }
        missing = [name for name, present in checks.items() if not present]
        if missing:
            raise ImportError("Missing " + ", ".join(missing))
    except (ImportError, OSError, SyntaxError, ValueError) as error:
        raise SystemExit(
            f"AgentIR preflight failed: {error}.\n"
            "From the repository root, initialize the public dependency with "
            "git submodule sync -- external/AgentIR && git submodule update --init --recursive, "
            "then run scripts/prepare_agentir.sh. "
            "If using a separate research checkout, select the adapted source through "
            "ACAR_AGENTIR for smoke_rollout.sh or PYTHONPATH for the direct rollout. "
            "No dependency files were changed."
        ) from error
    print(
        "AgentIR preflight passed: locked FAISS search and retrieved_docids recording are present."
    )


if __name__ == "__main__":
    preflight_agentir()
