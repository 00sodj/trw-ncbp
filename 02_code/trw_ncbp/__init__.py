"""TRW-NCBP shared core package."""

from .types import AuditResult, GraphData, SolveResult, check_all_finite, dump_strict_json, sanitize_json_value
from .graphs import (
    build_synthetic_suite,
    compute_graph_hash,
    derive_np_rng,
    derive_seed,
    derive_torch_generator,
    filter_active_directed_edges,
    generate_rb_inspired,
    generate_rb_inspired_500,
    generate_standard_model_rb,
    graph_to_directed_edges,
)
from .benchmarks import (
    CANONICAL_DIMACS_10,
    SATLIB_FAMILIES,
    BenchmarkManifestEntry,
    download_file_atomic,
    load_canonical_dimacs_suite,
    load_canonical_manifest_json,
    load_dimacs_clq_as_mis,
    load_satlib_cnf_as_mis,
    load_satlib_family_from_dir,
    safe_extract_tar_gz,
    sha256_file,
)
from .model import TreeReweightedNCBP, load_trw_checkpoint
from .spectral import (
    audit_full_network_jvp_spectral_radius,
    audit_theorem2_equilibrium_spectral_radius,
    measure_period2_diagnostics,
    summarize_spectral_audits,
)
from .solvers import (
    local_search_2opt,
    multistart_greedy_2opt,
    run_kamis_redumis,
    solve_highs_mis,
    solve_trw_replicas,
    verify_independent_set,
    verify_kamis_binary_provenance,
    write_kamis_build_stamp,
)
from .training import (
    TrainingItem,
    build_empirical_elite_pool,
    pack_training_batch,
    train_trw_model,
)
from .reporting import (
    CURRENT_SCHEMA_VERSION,
    REQUIRED_ARTIFACTS_BY_MODE,
    STATS_IMPL_VERSION,
    RunPublisher,
    bundle_source_snapshot,
    collect_code_hashes,
    collect_environment_metadata,
    derive_statistics_release,
    holm_bonferroni_adjust,
    load_legacy_verified_run,
    load_verified_run,
    paired_wilcoxon_from_diffs,
    paired_wilcoxon_pct_opt,
    paired_wilcoxon_report,
    summarize_multiseed_and_paired,
    summarize_per_instance_records,
    summarize_public_suite_records,
    validate_run_semantics,
    verify_derived_stats_provenance,
    verify_source_snapshot_members,
)
from .pipeline import (
    resolve_execution_depth_policy,
    run_public_suite_evaluation,
    run_validation_pareto_sweep,
)
