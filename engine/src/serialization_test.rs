use crate::RunError;
use crate::{HybridStats, LearningConfig, SeedReport, learn_indices};

#[test]
fn serialization_preserves_escaped_text_and_large_counters() {
    let text = "quote: \"; backslash: \\; newline: \n; control: \u{1}";
    let mut seeds = SeedReport::default();

    seeds.failure = Some(RunError::Solver(crate::SolverError(text.into())));

    let parsed: serde_json::Value = serde_json::from_str(&seeds.json()).unwrap();

    assert_eq!(parsed["failure"].as_str(), Some(text));

    let stats = HybridStats {
        score_us: u128::MAX,
        ..Default::default()
    };

    let parsed: serde_json::Value = serde_json::from_str(&stats.json()).unwrap();

    assert_eq!(
        parsed["score_us"].as_number().unwrap().to_string(),
        u128::MAX.to_string()
    );
}

#[test]
fn model_operations_serialize_as_data() {
    let model = crate::algebra::Hyp::zero(2);
    let parsed: serde_json::Value = serde_json::from_str(&model.json()).unwrap();

    assert_eq!(parsed["n"], 0);
    assert_eq!(parsed["roles"], serde_json::json!(["Internal", "Internal"]));

    let tables = parsed["rows"].as_array().unwrap();

    assert_eq!(tables.len(), model.rows.len());
    assert!(
        tables
            .iter()
            .all(|entry| entry[0].is_object() && entry[1].is_array())
    );
}

#[test]
fn reports_embed_objects_instead_of_json_strings() {
    let config = LearningConfig {
        mq: 1,
        polls: 1_000,
        ..Default::default()
    };

    let result = learn_indices(1, |_| false, &[], &config).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&result.seed_report_json()).unwrap();

    assert!(parsed["context_search"].is_object());
    assert!(parsed["context_search"]["search"].is_object());
}
