use crate::RunError;
use crate::{ExplorationStats, LearningConfig, SeedReport};

#[test]
fn serialization_preserves_escaped_text_and_large_counters() {
    let text = "quote: \"; backslash: \\; newline: \n; control: \u{1}";
    let seeds = SeedReport {
        failure: Some(RunError::from(crate::SolverError::Backend {
            source: Box::new(std::io::Error::other(text)),
        })),
        ..Default::default()
    };

    let parsed: serde_json::Value = serde_json::from_str(&seeds.json()).unwrap();

    assert_eq!(parsed["failure"].as_str(), Some(text));

    let stats = ExplorationStats {
        total_us: u128::MAX,
        ..Default::default()
    };

    let parsed: serde_json::Value = serde_json::to_value(&stats).unwrap();

    assert_eq!(
        parsed["total_us"].as_number().unwrap().to_string(),
        u128::MAX.to_string()
    );
}

#[test]
fn reports_embed_objects_instead_of_json_strings() {
    let config = LearningConfig {
        mq: 1,
        polls: 1_000,
        ..Default::default()
    };

    let result = crate::fixtures::learner()
        .learn_indices(1, |_| false, &[], &config)
        .unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&result.seed_report().json()).unwrap();

    assert!(parsed["context_search"].is_object());
    assert!(parsed["context_search"]["search"].is_object());
}
