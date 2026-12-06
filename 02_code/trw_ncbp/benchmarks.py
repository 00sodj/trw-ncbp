"""
Strict benchmark parsers (DIMACS .clq & SATLIB .cnf), byte-locked canonical manifests,
safe downloads, and SHA-256 provenance tracking (ISSUE-005, ISSUE-018).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import tarfile
import tempfile
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx


@dataclass(frozen=True)
class BenchmarkManifestEntry:
    instance_id: str
    family: str
    known_opt: int
    opt_source: str
    opt_certified: bool
    source_urls: Tuple[str, ...]
    expected_n: Optional[int] = None
    expected_mis_m: Optional[int] = None
    expected_sha256: Optional[str] = None


MANIFEST_FILE = Path(__file__).resolve().parent / "manifests" / "canonical_public_manifest.json"


def load_canonical_manifest_json() -> Dict[str, Any]:
    return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))


def _build_canonical_dimacs_10() -> Tuple[BenchmarkManifestEntry, ...]:
    data = load_canonical_manifest_json()
    entries = []
    for item in data["dimacs_canonical_10"]:
        entries.append(
            BenchmarkManifestEntry(
                instance_id=item["instance_id"],
                family="DIMACS",
                known_opt=int(item["known_opt"]),
                opt_source=item["opt_source"],
                opt_certified=bool(item["opt_certified"]),
                source_urls=tuple(item["source_urls"]),
                expected_n=int(item["expected_n"]),
                expected_mis_m=int(item["expected_mis_m"]),
                expected_sha256=str(item["expected_sha256"]),
            )
        )
    return tuple(entries)


CANONICAL_DIMACS_10: Tuple[BenchmarkManifestEntry, ...] = _build_canonical_dimacs_10()

SATLIB_FAMILIES: Dict[str, Dict[str, Any]] = {
    "CBS_k3_n100_m403_b10": {
        "url": "https://www.cs.ubc.ca/~hoos/SATLIB/Benchmarks/SAT/CBS/CBS_k3_n100_m403_b10.tar.gz",
        "expected_vars": 100,
        "expected_clauses": 403,
        "require_exact_clause_width": 3,
        "opt_source": "Satisfiable 3-SAT CBS benchmark (Hoos & Stuetzle 2000): exact MIS OPT = m = 403",
        "opt_certified": True,
    },
    "uf100-430": {
        "url": "https://www.cs.ubc.ca/~hoos/SATLIB/Benchmarks/SAT/RND3SAT/uf100-430.tar.gz",
        "expected_vars": 100,
        "expected_clauses": 430,
        "require_exact_clause_width": 3,
        "opt_source": "Satisfiable 3-SAT RND3SAT benchmark (Hoos & Stuetzle 2000): exact MIS OPT = m = 430",
        "opt_certified": True,
    },
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dimacs_clq_as_mis(
    filepath: str,
    strict_edge_count: bool = True,
    expected_sha256: Optional[str] = None,
) -> Tuple[nx.Graph, Dict[str, Any]]:
    """
    Strictly parse a DIMACS maximum-clique (.clq) file and return (G_complement, metadata).
    When `expected_sha256` is provided, rejects any file whose byte-level SHA-256 differs
    (even if N and M happen to match!).
    """
    actual_sha = sha256_file(filepath)
    if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
        raise ValueError(
            f"{filepath}: SHA-256 mismatch (got {actual_sha}, expected {expected_sha256})"
        )

    n_nodes: Optional[int] = None
    header_edges: Optional[int] = None
    problem_type: Optional[str] = None
    edges_set = set()
    raw_edge_lines = 0

    with open(filepath, "r", encoding="utf-8", errors="strict") as f:
        for line_no, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line or line.startswith("c"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "p":
                if n_nodes is not None:
                    raise ValueError(f"{filepath}:{line_no}: duplicate 'p' header line")
                if len(parts) < 4:
                    raise ValueError(f"{filepath}:{line_no}: malformed 'p' header: {line!r}")
                problem_type = parts[1].lower()
                if problem_type not in ("edge", "col", "edges"):
                    raise ValueError(f"{filepath}:{line_no}: unsupported DIMACS type {problem_type!r}")
                n_nodes = int(parts[2])
                header_edges = int(parts[3])
                if n_nodes <= 0 or header_edges < 0:
                    raise ValueError(f"{filepath}:{line_no}: invalid header counts N={n_nodes}, M={header_edges}")
            elif tag == "e":
                if n_nodes is None:
                    raise ValueError(f"{filepath}:{line_no}: edge encountered before 'p' header")
                if len(parts) < 3:
                    raise ValueError(f"{filepath}:{line_no}: malformed edge line: {line!r}")
                u_1, v_1 = int(parts[1]), int(parts[2])
                if not (1 <= u_1 <= n_nodes and 1 <= v_1 <= n_nodes):
                    raise ValueError(f"{filepath}:{line_no}: out-of-range vertex ({u_1}, {v_1}) for N={n_nodes}")
                if u_1 == v_1:
                    raise ValueError(f"{filepath}:{line_no}: self-loop ({u_1}, {v_1}) not allowed in .clq")
                u, v = u_1 - 1, v_1 - 1
                a, b = (u, v) if u < v else (v, u)
                raw_edge_lines += 1
                edges_set.add((a, b))

    if n_nodes is None or header_edges is None:
        raise ValueError(f"{filepath}: missing 'p edge/col' header")

    n_unique = len(edges_set)
    if strict_edge_count and n_unique != header_edges:
        raise ValueError(
            f"{filepath}: unique edge count {n_unique} != header M={header_edges} (raw lines={raw_edge_lines})"
        )

    G_clq = nx.Graph()
    G_clq.add_nodes_from(range(n_nodes))
    G_clq.add_edges_from(edges_set)
    G_mis = nx.complement(G_clq)

    meta = {
        "filepath": os.path.abspath(filepath),
        "file_sha256": actual_sha,
        "problem_type": problem_type,
        "N": n_nodes,
        "clique_M_header": header_edges,
        "clique_M_unique": n_unique,
        "mis_M": G_mis.number_of_edges(),
    }
    return G_mis, meta


def load_satlib_cnf_as_mis(
    filepath: str,
    strict_clause_count: bool = True,
    require_exact_clause_width: Optional[int] = None,
    expected_sha256: Optional[str] = None,
) -> Tuple[nx.Graph, int, Dict[str, Any]]:
    """
    Strictly parse a DIMACS CNF (.cnf) file using `0` as clause terminator.
    Validates optional SHA-256, `p cnf` header, variable bounds, exact clause count,
    and optional exact clause width (e.g., 3 for 3-CNF).
    """
    actual_sha = sha256_file(filepath)
    if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
        raise ValueError(
            f"{filepath}: SHA-256 mismatch (got {actual_sha}, expected {expected_sha256})"
        )

    n_vars: Optional[int] = None
    n_clauses_header: Optional[int] = None
    clauses: List[List[int]] = []
    cur_clause: List[int] = []

    with open(filepath, "r", encoding="utf-8", errors="strict") as f:
        for line_no, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line or line.startswith("c"):
                continue
            if line.startswith("%"):
                break
            if line.startswith("p"):
                if n_vars is not None:
                    raise ValueError(f"{filepath}:{line_no}: duplicate 'p cnf' header")
                parts = line.split()
                if len(parts) < 4 or parts[1].lower() != "cnf":
                    raise ValueError(f"{filepath}:{line_no}: malformed 'p cnf' header: {line!r}")
                n_vars = int(parts[2])
                n_clauses_header = int(parts[3])
                if n_vars <= 0 or n_clauses_header <= 0:
                    raise ValueError(f"{filepath}:{line_no}: invalid CNF header n_vars={n_vars}, n_clauses={n_clauses_header}")
                continue

            if n_vars is None:
                raise ValueError(f"{filepath}:{line_no}: clause data before 'p cnf' header")

            for tok in line.split():
                val = int(tok)
                if val == 0:
                    if not cur_clause:
                        raise ValueError(f"{filepath}:{line_no}: empty clause encountered (bare 0)")
                    if require_exact_clause_width is not None and len(cur_clause) != int(require_exact_clause_width):
                        raise ValueError(
                            f"{filepath}:{line_no}: clause width {len(cur_clause)} != required {require_exact_clause_width}"
                        )
                    clauses.append(cur_clause)
                    cur_clause = []
                else:
                    if abs(val) > n_vars:
                        raise ValueError(f"{filepath}:{line_no}: literal {val} exceeds declared n_vars={n_vars}")
                    cur_clause.append(val)

    if cur_clause:
        raise ValueError(f"{filepath}: unterminated trailing clause without '0': {cur_clause}")
    if n_vars is None or n_clauses_header is None:
        raise ValueError(f"{filepath}: missing 'p cnf' header")
    if strict_clause_count and len(clauses) != n_clauses_header:
        raise ValueError(f"{filepath}: parsed {len(clauses)} clauses != header {n_clauses_header}")

    G = nx.Graph()
    lit_to_nodes: Dict[int, List[int]] = defaultdict(list)
    node_id = 0
    for cl in clauses:
        cl_nodes = []
        for lit in cl:
            G.add_node(node_id)
            cl_nodes.append(node_id)
            lit_to_nodes[lit].append(node_id)
            node_id += 1
        for i in range(len(cl_nodes)):
            for j in range(i + 1, len(cl_nodes)):
                G.add_edge(cl_nodes[i], cl_nodes[j])

    for lit, nodes in list(lit_to_nodes.items()):
        if lit > 0 and (-lit) in lit_to_nodes:
            for u in nodes:
                for v in lit_to_nodes[-lit]:
                    G.add_edge(u, v)

    meta = {
        "filepath": os.path.abspath(filepath),
        "file_sha256": actual_sha,
        "n_vars": n_vars,
        "n_clauses_header": n_clauses_header,
        "n_clauses_parsed": len(clauses),
        "N": G.number_of_nodes(),
        "M": G.number_of_edges(),
    }
    return G, len(clauses), meta


def download_file_atomic(
    url: str,
    dest_path: str,
    timeout: float = 30.0,
    min_bytes: int = 16,
    expected_sha256: Optional[str] = None,
) -> str:
    """Download to a temp file, verify min_bytes and optional expected_sha256 BEFORE moving into place."""
    parent = os.path.dirname(os.path.abspath(dest_path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".dl_", dir=parent)
    os.close(fd)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TRW-NCBP-BenchmarkLoader/2.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out:
            length_header = resp.headers.get("Content-Length")
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
        size = os.path.getsize(tmp_path)
        if length_header is not None and size != int(length_header):
            raise OSError(f"Incomplete download: received {size} of {length_header} bytes")
        if size < min_bytes:
            raise ValueError(f"Downloaded file too small ({size} bytes < {min_bytes}) from {url}")
        digest = sha256_file(tmp_path)
        if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
            raise ValueError(
                f"Downloaded SHA-256 mismatch for {url}: got {digest}, expected {expected_sha256}"
            )
        os.replace(tmp_path, dest_path)
        return digest
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def safe_extract_tar_gz(tar_path: str, dest_dir: str) -> List[str]:
    """Safely extract a .tar.gz archive, blocking symlinks, hardlinks, and path traversal."""
    dest_abs = os.path.abspath(dest_dir)
    os.makedirs(dest_abs, exist_ok=True)
    extracted: List[str] = []
    with tarfile.open(tar_path, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            if m.issym() or m.islnk():
                raise ValueError(f"Refusing symlink/hardlink in archive: {m.name}")
            target = os.path.abspath(os.path.join(dest_abs, m.name))
            if not (target == dest_abs or target.startswith(dest_abs + os.sep)):
                raise ValueError(f"Archive path traversal blocked: {m.name}")
        for m in members:
            if m.isfile():
                tar.extract(m, path=dest_abs)
                extracted.append(os.path.abspath(os.path.join(dest_abs, m.name)))
    return sorted(extracted)


def load_satlib_family_from_dir(
    cache_root: str,
    family_name: str = "CBS_k3_n100_m403_b10",
    n_eval: int = 50,
    download: bool = False,
    use_canonical_manifest: bool = True,
    manifest_instances: Optional[Sequence[Dict[str, Any]]] = None,
    require_all: bool = True,
) -> Tuple[List[Tuple[str, nx.Graph, int, Dict[str, Any]]], Dict[str, Any]]:
    """
    Load a fixed SATLIB family from its isolated cache subdirectory (`cache_root/<family_name>`).

    ISSUE-018 fix:
      - By default (`use_canonical_manifest=True` for `CBS_k3_n100_m403_b10` or explicit
        `manifest_instances`), selects EXACTLY the manifest-pinned instance IDs in manifest order,
        verifying each file's byte-level SHA-256, `n_vars`, `n_clauses`, and exact 3-CNF width.
      - Adding, removing, or reordering unrelated `.cnf` files in cache NEVER changes which
        instances are selected; any missing or modified pinned instance raises FileNotFoundError/ValueError.
    """
    if family_name not in SATLIB_FAMILIES:
        raise ValueError(f"Unknown SATLIB family {family_name!r}; expected one of {list(SATLIB_FAMILIES)}")

    spec = SATLIB_FAMILIES[family_name]
    family_dir = os.path.join(cache_root, family_name)
    os.makedirs(family_dir, exist_ok=True)

    def _index_cnfs_by_basename() -> Dict[str, str]:
        idx: Dict[str, str] = {}
        for root, _, files in os.walk(family_dir):
            for fn in sorted(files):
                if fn.endswith(".cnf"):
                    idx[fn] = os.path.join(root, fn)
        return idx

    cnf_map = _index_cnfs_by_basename()
    if not cnf_map and download:
        tar_path = os.path.join(family_dir, f"{family_name}.tar.gz")
        download_file_atomic(spec["url"], tar_path)
        safe_extract_tar_gz(tar_path, family_dir)
        cnf_map = _index_cnfs_by_basename()

    pinned_list: Optional[List[Dict[str, Any]]] = None
    if manifest_instances is not None:
        pinned_list = list(manifest_instances)
    elif use_canonical_manifest and family_name == "CBS_k3_n100_m403_b10":
        pinned_list = list(load_canonical_manifest_json()["satlib_cbs_50"]["instances"])[: int(n_eval)]

    instances: List[Tuple[str, nx.Graph, int, Dict[str, Any]]] = []
    missing: List[str] = []

    if pinned_list is not None:
        for entry in pinned_list:
            iid = entry["instance_id"]
            if iid not in cnf_map:
                missing.append(iid)
                continue
            fp = cnf_map[iid]
            G_sat, n_cl, meta = load_satlib_cnf_as_mis(
                fp,
                strict_clause_count=True,
                require_exact_clause_width=spec.get("require_exact_clause_width"),
                expected_sha256=entry.get("expected_sha256"),
            )
            if meta["n_vars"] != spec["expected_vars"] or n_cl != spec["expected_clauses"]:
                raise ValueError(
                    f"Family mismatch in {fp}: got n_vars={meta['n_vars']}, m={n_cl}, "
                    f"expected ({spec['expected_vars']}, {spec['expected_clauses']}) for {family_name}"
                )
            if entry.get("expected_n") is not None and meta["N"] != int(entry["expected_n"]):
                raise ValueError(f"{iid}: N={meta['N']} != expected {entry['expected_n']}")
            if entry.get("expected_m") is not None and meta["M"] != int(entry["expected_m"]):
                raise ValueError(f"{iid}: M={meta['M']} != expected {entry['expected_m']}")
            meta["family"] = family_name
            meta["opt_source"] = spec["opt_source"]
            meta["opt_certified"] = spec["opt_certified"]
            instances.append((iid, G_sat, n_cl, meta))

        if require_all and missing:
            raise FileNotFoundError(
                f"Missing {len(missing)}/{len(pinned_list)} pinned SATLIB instances in {family_dir}: {missing[:5]}"
            )
    else:
        if not cnf_map:
            raise FileNotFoundError(f"No .cnf files found for SATLIB family {family_name!r} in {family_dir}")
        all_names = sorted(cnf_map.keys())
        if require_all and len(all_names) < int(n_eval):
            raise FileNotFoundError(
                f"Requested {n_eval} SATLIB instances, but only {len(all_names)} exist in {family_dir}"
            )
        n_pick = min(int(n_eval), len(all_names))
        step = max(1, len(all_names) // n_pick)
        for iid in all_names[::step][:n_pick]:
            fp = cnf_map[iid]
            G_sat, n_cl, meta = load_satlib_cnf_as_mis(
                fp,
                strict_clause_count=True,
                require_exact_clause_width=spec.get("require_exact_clause_width"),
            )
            if meta["n_vars"] != spec["expected_vars"] or n_cl != spec["expected_clauses"]:
                raise ValueError(f"Family mismatch in {fp}")
            meta["family"] = family_name
            meta["opt_source"] = spec["opt_source"]
            meta["opt_certified"] = spec["opt_certified"]
            instances.append((iid, G_sat, n_cl, meta))

    manifest = {
        "family": family_name,
        "cache_dir": os.path.abspath(family_dir),
        "manifest_locked": pinned_list is not None,
        "n_expected": len(pinned_list) if pinned_list is not None else int(n_eval),
        "n_selected": len(instances),
        "missing": missing,
        "expected_vars": spec["expected_vars"],
        "expected_clauses": spec["expected_clauses"],
        "opt_certified": spec["opt_certified"],
        "instances": [
            {"instance_id": name, "opt": opt, "N": m["N"], "M": m["M"], "file_sha256": m["file_sha256"]}
            for name, _, opt, m in instances
        ],
    }
    return instances, manifest


def load_canonical_dimacs_suite(
    cache_dir: str,
    manifest_entries: Sequence[BenchmarkManifestEntry] = CANONICAL_DIMACS_10,
    download: bool = False,
    require_all: bool = True,
    verify_sha256: bool = True,
) -> Tuple[List[Tuple[str, nx.Graph, int, Dict[str, Any]]], Dict[str, Any]]:
    """
    Load the fixed byte-locked canonical DIMACS suite from `cache_dir`, verifying SHA-256,
    N, complement M, and OPT provenance. Fails loudly on hash mismatch or missing files.
    """
    os.makedirs(cache_dir, exist_ok=True)
    loaded: List[Tuple[str, nx.Graph, int, Dict[str, Any]]] = []
    missing: List[str] = []
    download_errors: Dict[str, List[str]] = {}

    for entry in manifest_entries:
        local_fp = os.path.join(cache_dir, f"{entry.instance_id}.clq")
        exp_sha = entry.expected_sha256 if verify_sha256 else None
        if not os.path.exists(local_fp) and download:
            errors = download_errors.setdefault(entry.instance_id, [])
            for mirror_index, url in enumerate(entry.source_urls, start=1):
                for _ in range(3):
                    try:
                        download_file_atomic(url, local_fp, expected_sha256=exp_sha)
                        break
                    except urllib.error.HTTPError as exc:
                        errors.append(f"mirror {mirror_index}: HTTP {exc.code}")
                        if exc.code not in (408, 429) and not 500 <= exc.code < 600:
                            break
                    except (OSError, http.client.HTTPException) as exc:
                        errors.append(f"mirror {mirror_index}: {type(exc).__name__}")
                    except ValueError as exc:
                        errors.append(f"mirror {mirror_index}: {exc}")
                        break
                if os.path.isfile(local_fp):
                    break
        if not os.path.exists(local_fp):
            missing.append(entry.instance_id)
            continue

        G_mis, meta = load_dimacs_clq_as_mis(local_fp, strict_edge_count=True, expected_sha256=exp_sha)
        if entry.expected_n is not None and G_mis.number_of_nodes() != entry.expected_n:
            raise ValueError(f"{entry.instance_id}: N={G_mis.number_of_nodes()} != expected {entry.expected_n}")
        if entry.expected_mis_m is not None and G_mis.number_of_edges() != entry.expected_mis_m:
            raise ValueError(f"{entry.instance_id}: MIS M={G_mis.number_of_edges()} != expected {entry.expected_mis_m}")

        meta.update({
            "instance_id": entry.instance_id,
            "known_opt": entry.known_opt,
            "opt_source": entry.opt_source,
            "opt_certified": entry.opt_certified,
            "expected_sha256": entry.expected_sha256,
            "source_urls": list(entry.source_urls),
        })
        loaded.append((entry.instance_id, G_mis, entry.known_opt, meta))

    if require_all and missing:
        diagnostics = {name: download_errors[name] for name in missing if download_errors.get(name)}
        detail = f" Download attempts: {diagnostics}" if diagnostics else ""
        raise FileNotFoundError(f"Missing {len(missing)} canonical DIMACS instances: {missing}.{detail}")

    manifest = {
        "family": "DIMACS_canonical_10",
        "sha256_verified": bool(verify_sha256),
        "expected_count": len(manifest_entries),
        "loaded_count": len(loaded),
        "missing": missing,
        "instances": [m for _, _, _, m in loaded],
    }
    return loaded, manifest
