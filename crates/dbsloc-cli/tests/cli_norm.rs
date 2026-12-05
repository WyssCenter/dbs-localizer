// SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
// SPDX-License-Identifier: GPL-3.0-only

mod common;

use common::{dataset, run_args, s};

#[test]
fn norm_refine_without_a_normalization_exits_1_with_its_code() {
    let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
    let root = dataset(dir.path(), "4");
    let rs = s(&root);
    for extra in [&[][..], &["--revert"][..]] {
        let mut args = vec!["norm", "refine", rs.as_str(), "4"];
        args.extend_from_slice(extra);
        let out = run_args(&args);
        assert_eq!(out.code, 1, "{}", out.stderr);
        assert!(
            out.stderr
                .contains("dbsloc: error: refine: E_REFINE_norm: no normalization of this subject for template "),
            "{}",
            out.stderr
        );
        assert!(!root
            .join("derivatives/leaddbs/sub-4/locks/refine.json")
            .exists());
    }
}

#[test]
fn norm_refine_usage_errors_exit_2() {
    assert_eq!(run_args(&["norm", "refine"]).code, 2);
    assert_eq!(
        run_args(&["norm", "refine", "a", "1", "--nonsense"]).code,
        2
    );
    let help = run_args(&["norm", "refine", "--help"]);
    assert_eq!(help.code, 0);
    assert!(help.stdout.contains("--revert"), "{}", help.stdout);
    assert!(help.stdout.contains("--output-dir"), "{}", help.stdout);
}

#[test]
fn norm_export_leaddbs_without_a_normalization_exits_1_and_writes_nothing() {
    let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
    let root = dataset(dir.path(), "4");
    let rs = s(&root);
    let out = run_args(&["norm", "export-leaddbs", rs.as_str(), "4"]);
    assert_eq!(out.code, 1, "{}", out.stderr);
    assert!(
        out.stderr.contains(
            "dbsloc: error: refine: E_REFINE_norm: no normalization of this subject for template "
        ),
        "{}",
        out.stderr
    );
    assert!(!root
        .join("derivatives/leaddbs/sub-4/normalization/transformations")
        .exists());
}

#[test]
fn norm_export_leaddbs_usage_errors_exit_2() {
    assert_eq!(run_args(&["norm", "export-leaddbs"]).code, 2);
    assert_eq!(
        run_args(&["norm", "export-leaddbs", "a", "1", "--revert"]).code,
        2
    );
    let help = run_args(&["norm", "export-leaddbs", "--help"]);
    assert_eq!(help.code, 0);
    assert!(help.stdout.contains("--output-dir"), "{}", help.stdout);
}
