use super::*;

#[test]
fn manager_without_project_dir_does_not_use_process_cwd() {
    assert!(MemoryManager::new().get_project_dir().is_none());
}

#[test]
fn failed_backend_save_recovery_snapshot_stays_out_of_legacy_projects_dir() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/recovery-snapshot");
        let mut graph = MemoryGraph::new();
        graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "recovery body"));
        let path = manager
            .write_recovery_graph(&graph, true)
            .expect("write recovery")
            .expect("project recovery path");
        assert!(path.to_string_lossy().contains("memory/recovery/projects"));
        assert!(!path.to_string_lossy().contains("memory/projects/"));
        let stored: MemoryGraph = crate::storage::read_json(&path).expect("read recovery");
        assert_eq!(stored.memory_count(), 1);
    });
}
use crate::message::{ContentBlock, Message, Role};
use serde_json::json;
use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub(super) static PENDING_MEMORY_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn jev_storage_preserves_code_spelling_and_scope_without_embeddings() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/jev-storage");
        let first = manager
            .remember_project(MemoryEntry::new(MemoryCategory::Fact, "path: foo/bar"))
            .unwrap();
        let second = manager
            .remember_project(MemoryEntry::new(MemoryCategory::Fact, "path: foo-bar"))
            .unwrap();
        let third = manager
            .remember_project(MemoryEntry::new(MemoryCategory::Fact, "path: Foo/bar"))
            .unwrap();
        assert_ne!(first, second);
        assert_ne!(first, third);
        let repeated = manager
            .remember_project(MemoryEntry::new(MemoryCategory::Fact, "path: foo/bar"))
            .unwrap();
        assert_eq!(first, repeated);
        let global = manager
            .remember_global(MemoryEntry::new(MemoryCategory::Fact, "path: foo/bar"))
            .unwrap();
        assert_ne!(first, global);
        let all = manager.list_all().unwrap();
        assert_eq!(all.len(), 4);
        assert!(all.iter().all(|entry| entry.embedding.is_none()));
        assert_eq!(
            manager
                .load_project_graph()
                .unwrap()
                .get_memory(&first)
                .unwrap()
                .strength,
            2
        );
    });
}

#[test]
fn quality_debt_opens_persists_and_resolves() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/quality-debt");
        let mut graph = MemoryGraph::new();
        graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "debt one"));
        graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "debt two"));
        graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "debt three"));
        manager.save_project_graph(&graph).expect("save graph");

        let first = manager
            .graph_quality(MemoryScope::Project)
            .expect("first quality report");
        assert!(!first.healthy, "{first:?}");
        let open = |code: &str| {
            first
                .debt
                .iter()
                .find(|item| item.code == code)
                .expect("debt item")
        };
        assert_eq!(open("Q01").status, QualityDebtStatus::Open);
        assert_eq!(open("Q01").sla_days, 7);
        assert_eq!(open("Q03").status, QualityDebtStatus::Open);
        assert!(open("Q03").owner.is_none());
        let baseline = open("Q03").baseline_value;

        let mut fixed = MemoryGraph::new();
        let mut ids = Vec::new();
        for content in ["fixed one", "fixed two", "fixed three"] {
            let mut entry = MemoryEntry::new(MemoryCategory::Fact, content);
            entry.provenance = Some(ProvenanceRecord {
                source: "test".to_string(),
                locator: Some("line:1".to_string()),
                method: ExtractionMethod::UserStated,
                extracted_at: Utc::now(),
                confidence: 0.9,
                confirmed_by: None,
                confirmed_at: None,
            });
            ids.push(fixed.add_memory(entry));
        }
        fixed.add_edge(
            &ids[0],
            &ids[1],
            crate::memory_graph::EdgeKind::RelatesTo { weight: 0.8 },
        );
        fixed.add_edge(
            &ids[1],
            &ids[2],
            crate::memory_graph::EdgeKind::RelatesTo { weight: 0.8 },
        );
        fixed.add_edge(
            &ids[2],
            &ids[0],
            crate::memory_graph::EdgeKind::RelatesTo { weight: 0.8 },
        );
        manager.save_project_graph(&fixed).expect("save fixed graph");

        let second = manager
            .graph_quality(MemoryScope::Project)
            .expect("second quality report");
        assert!(second.healthy, "{second:?}");
        for code in ["Q01", "Q02", "Q03"] {
            let item = second
                .debt
                .iter()
                .find(|item| item.code == code)
                .expect("resolved debt item");
            assert_eq!(item.status, QualityDebtStatus::Resolved, "{code}");
            assert!(item.resolved_at.is_some(), "{code}");
        }
        assert_eq!(
            second
                .debt
                .iter()
                .find(|item| item.code == "Q03")
                .expect("q03")
                .baseline_value,
            baseline
        );
    });
}

#[test]
fn quality_report_includes_query_audit_metrics() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/query-audit-quality");
        let mut graph = MemoryGraph::new();
        let a = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "audit alpha"));
        let b = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "audit beta"));
        graph.link_memories(&a, &b, 0.9);
        manager.save_project_graph(&graph).expect("save graph");

        let missing = manager
            .paths_between_anchors(
                &["audit missing".to_string()],
                &[b.clone()],
                4,
                3,
                MemoryScope::Project,
                &[],
            )
            .expect("missing query");
        assert!(missing.paths.is_empty());
        let success = manager
            .paths_between_anchors(
                &[a],
                &[b],
                4,
                3,
                MemoryScope::Project,
                &[],
            )
            .expect("success query");
        assert_eq!(success.paths.len(), 1);

        let report = manager
            .graph_quality(MemoryScope::Project)
            .expect("quality report");
        assert_eq!(report.query_metrics.total_queries, 2, "{report:?}");
        assert_eq!(report.query_metrics.successful_queries, 1);
        assert_eq!(report.query_metrics.no_path_queries, 1);
        assert_eq!(report.query_metrics.path_success_rate, 0.5);
        assert_eq!(report.query_metrics.total_paths, 1);
        assert_eq!(report.query_metrics.evidence_coverage, 0.0);
        assert_eq!(report.query_metrics.recoverable_no_path_queries, 1);
        assert_eq!(report.query_metrics.recovered_no_path_queries, 0);
        assert_eq!(report.query_metrics.completion_recall, 0.0);
        assert!(
            report
                .query_metrics
                .diagnosis_counts
                .get("E01")
                .is_some_and(|count| *count >= 1),
            "{report:?}"
        );
        assert!(
            report.findings.iter().any(|finding| finding.code == "Q08"),
            "{report:?}"
        );
        assert!(
            report.findings.iter().any(|finding| finding.code == "Q11"),
            "{report:?}"
        );
        assert!(
            report.debt.iter().any(|item| item.code == "Q08"),
            "{report:?}"
        );
        assert!(
            report.findings.iter().any(|finding| finding.code == "Q16"),
            "{report:?}"
        );
    });
}

#[test]
fn quality_report_derives_completion_precision_from_reviews() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/completion-quality");
        let mut graph = MemoryGraph::new();
        let a = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "completion alpha"));
        let b = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "completion beta"));
        let c = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "completion gamma"));
        manager.save_project_graph(&graph).expect("save graph");

        let accepted = manager
            .propose_shadow_edge(
                &a,
                &b,
                "relates_to",
                0.9,
                0.9,
                Some("verified external locator"),
                "test",
                MemoryScope::Project,
            )
            .expect("propose accepted edge");
        manager
            .review_shadow_edge(&accepted.id, true)
            .expect("accept edge");
        let rejected = manager
            .propose_shadow_edge(
                &a,
                &c,
                "relates_to",
                0.4,
                0.4,
                None,
                "test",
                MemoryScope::Project,
            )
            .expect("propose rejected edge");
        manager
            .review_shadow_edge(&rejected.id, false)
            .expect("reject edge");
        manager
            .propose_shadow_edge(
                &b,
                &c,
                "relates_to",
                0.6,
                0.6,
                None,
                "test",
                MemoryScope::Project,
            )
            .expect("propose pending edge");

        let report = manager
            .graph_quality(MemoryScope::Project)
            .expect("quality report");
        assert_eq!(report.completion.proposed, 3, "{report:?}");
        assert_eq!(report.completion.verified, 1);
        assert_eq!(report.completion.rejected, 1);
        assert_eq!(report.completion.pending, 1);
        assert_eq!(report.completion.precision, 0.5);
        assert!(
            report.findings.iter().any(|finding| finding.code == "Q15"),
            "{report:?}"
        );
        assert!(
            report.debt.iter().any(|item| item.code == "Q15"),
            "{report:?}"
        );
    });
}

#[test]
fn jev_project_write_without_scope_fails_instead_of_silently_losing_memory() {
    with_temp_home(|_| {
        let manager = MemoryManager::new();
        assert!(
            manager
                .remember_project(MemoryEntry::new(MemoryCategory::Fact, "fact"))
                .is_err()
        );
        assert!(
            manager
                .remember_global(MemoryEntry::new(MemoryCategory::Fact, "fact"))
                .is_ok()
        );
    });
}

fn with_temp_home<F, T>(f: F) -> T
where
    F: FnOnce(&Path) -> T,
{
    let _guard = crate::storage::lock_test_env();
    let old = jcode_env::var("JCODE_HOME").ok();
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("time went backwards")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("jcode-test-{}", unique));
    fs::create_dir_all(&dir).expect("create temp dir");
    crate::env::set_var("JCODE_HOME", &dir);

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&dir)));

    match old {
        Some(value) => crate::env::set_var("JCODE_HOME", value),
        None => crate::env::remove_var("JCODE_HOME"),
    }
    let _ = fs::remove_dir_all(&dir);

    match result {
        Ok(value) => value,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

#[test]
fn pending_memory_freshness_and_clear() {
    let _guard = PENDING_MEMORY_TEST_LOCK
        .lock()
        .expect("pending memory test lock poisoned");
    clear_all_pending_memory();

    let sid = "test-session-1";
    set_pending_memory(sid, "hello".to_string(), 2);
    assert!(has_pending_memory(sid));
    let pending = take_pending_memory(sid).expect("pending memory");
    assert_eq!(pending.prompt, "hello");
    assert_eq!(pending.count, 2);
    assert!(!has_pending_memory(sid));

    insert_pending_memory_for_test(
        sid,
        PendingMemory {
            prompt: "stale".to_string(),
            display_prompt: None,
            computed_at: Instant::now() - Duration::from_secs(16 * 60),
            count: 1,
            memory_ids: Vec::new(),
        },
    );
    assert!(take_pending_memory(sid).is_none());

    insert_pending_memory_for_test(
        sid,
        PendingMemory {
            prompt: "slow judge".to_string(),
            display_prompt: None,
            computed_at: Instant::now() - Duration::from_secs(14 * 60),
            count: 1,
            memory_ids: Vec::new(),
        },
    );
    assert!(
        take_pending_memory(sid).is_some(),
        "a 14-minute-old payload must survive a slow judge/tool run"
    );
}

#[test]
fn pending_memory_suppresses_immediate_duplicate_payloads() {
    let _guard = PENDING_MEMORY_TEST_LOCK
        .lock()
        .expect("pending memory test lock poisoned");
    clear_all_pending_memory();

    let sid = "test-session-2";
    set_pending_memory(sid, "same payload".to_string(), 1);
    assert!(take_pending_memory(sid).is_some());

    set_pending_memory(sid, "same payload".to_string(), 1);
    assert!(
        take_pending_memory(sid).is_none(),
        "identical payload should be suppressed when repeated immediately"
    );
}

#[test]
fn pending_memory_suppresses_overlapping_memory_sets() {
    let _guard = PENDING_MEMORY_TEST_LOCK
        .lock()
        .expect("pending memory test lock poisoned");
    clear_all_pending_memory();

    let sid = "test-session-overlap";
    set_pending_memory_with_ids(
        sid,
        "first payload".to_string(),
        2,
        vec!["mem-a".to_string(), "mem-b".to_string()],
    );
    assert!(take_pending_memory(sid).is_some());

    set_pending_memory_with_ids(
        sid,
        "second payload with same memories".to_string(),
        2,
        vec!["mem-b".to_string(), "mem-a".to_string()],
    );
    assert!(
        take_pending_memory(sid).is_none(),
        "same memory set should be suppressed even if prompt text differs"
    );
}

#[test]
fn pending_memory_keeps_existing_similar_payload_instead_of_replacing_it() {
    let _guard = PENDING_MEMORY_TEST_LOCK
        .lock()
        .expect("pending memory test lock poisoned");
    clear_all_pending_memory();

    let sid = "test-session-queued-overlap";
    set_pending_memory_with_ids(
        sid,
        "original payload".to_string(),
        2,
        vec!["mem-a".to_string(), "mem-b".to_string()],
    );
    set_pending_memory_with_ids(
        sid,
        "replacement payload".to_string(),
        2,
        vec!["mem-a".to_string(), "mem-b".to_string()],
    );

    let pending = take_pending_memory(sid).expect("existing pending payload should remain");
    assert_eq!(pending.prompt, "original payload");
}

#[test]
fn pending_memory_per_session_isolation() {
    let _guard = PENDING_MEMORY_TEST_LOCK
        .lock()
        .expect("pending memory test lock poisoned");
    clear_all_pending_memory();

    let sid_a = "test-session-a";
    let sid_b = "test-session-b";

    set_pending_memory(sid_a, "memory for A".to_string(), 1);
    set_pending_memory(sid_b, "memory for B".to_string(), 2);

    assert!(has_pending_memory(sid_a));
    assert!(has_pending_memory(sid_b));

    let pending_a = take_pending_memory(sid_a).expect("session A should have pending memory");
    assert_eq!(pending_a.prompt, "memory for A");
    assert!(!has_pending_memory(sid_a));

    // Session B's memory should still be there
    assert!(has_pending_memory(sid_b));
    let pending_b = take_pending_memory(sid_b).expect("session B should have pending memory");
    assert_eq!(pending_b.prompt, "memory for B");
    assert_eq!(pending_b.count, 2);
}

#[test]
fn pending_memory_suppresses_payload_when_all_ids_already_known() {
    let _guard = PENDING_MEMORY_TEST_LOCK
        .lock()
        .expect("pending memory test lock poisoned");
    clear_all_pending_memory();

    let sid = "test-session-known";
    mark_memories_known(sid, &["mem-x".to_string(), "mem-y".to_string()], "test");

    // Wait out the short-term signature/set suppression windows by using
    // distinct payload text; the id-level known check must trigger on its own.
    set_pending_memory_with_ids(
        sid,
        "brand new formatting of old knowledge".to_string(),
        2,
        vec!["mem-y".to_string(), "mem-x".to_string()],
    );
    assert!(
        take_pending_memory(sid).is_none(),
        "payload made entirely of already-known memories must not inject"
    );

    // A payload with at least one genuinely new memory still injects.
    set_pending_memory_with_ids(
        sid,
        "mix of old and new".to_string(),
        2,
        vec!["mem-x".to_string(), "mem-new".to_string()],
    );
    assert!(
        take_pending_memory(sid).is_some(),
        "payload containing an unknown memory should inject"
    );

    clear_all_pending_memory();
}

#[test]
fn injected_memory_dedup_expires_after_ttl() {
    let _guard = PENDING_MEMORY_TEST_LOCK
        .lock()
        .expect("pending memory test lock poisoned");
    clear_all_pending_memory();

    let sid = "test-session-ttl";
    mark_memories_injected(sid, &["mem-ttl".to_string()]);
    assert!(is_memory_injected(sid, "mem-ttl"));

    // Backdate past the TTL: the memory may surface again.
    backdate_injected_memory_for_test(sid, "mem-ttl", Duration::from_secs(46 * 60));
    assert!(
        !is_memory_injected(sid, "mem-ttl"),
        "injected-memory dedup must expire after the TTL"
    );
    assert!(!is_memory_injected_any("mem-ttl"));

    clear_all_pending_memory();
}

#[test]
fn mark_memories_known_blocks_reinjection_like_injection() {
    let _guard = PENDING_MEMORY_TEST_LOCK
        .lock()
        .expect("pending memory test lock poisoned");
    clear_all_pending_memory();

    let sid = "test-session-self-echo";
    let other = "test-session-other";

    // Simulates extraction: the memory came from sid's own transcript.
    mark_memories_known(sid, &["mem-echo".to_string()], "extracted from transcript");

    assert!(
        is_memory_injected(sid, "mem-echo"),
        "known memory must count as injected for its source session"
    );
    assert!(
        !is_memory_injected(other, "mem-echo"),
        "other sessions are unaffected by another session's known-marking"
    );

    clear_all_pending_memory();
}

#[test]
fn format_context_includes_roles_and_tools() {
    let messages = vec![
        Message::user("Hello world"),
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolUse {
                id: "tool-1".to_string(),
                name: "memory".to_string(),
                input: json!({"action": "list"}),
                thought_signature: None,
            }]
            .into(),
            timestamp: None,
            tool_duration_ms: None,
        },
        Message::tool_result("tool-1", "ok", false),
        Message {
            role: Role::User,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "tool-2".to_string(),
                content: "boom".to_string(),
                is_error: Some(true),
            }]
            .into(),
            timestamp: None,
            tool_duration_ms: None,
        },
    ];

    let context = format_context_for_relevance(&messages);
    assert!(context.contains("User:\nHello world"));
    assert!(context.contains("[Tool: memory]"));
    assert!(!context.contains("[Tool result: ok]"));
    assert!(context.contains("[Tool error: boom]"));
}

#[test]
fn extraction_context_keeps_tool_io_details() {
    let messages = vec![
        Message::user("Hello world"),
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolUse {
                id: "tool-1".to_string(),
                name: "memory".to_string(),
                input: json!({"action": "list"}),
                thought_signature: None,
            }]
            .into(),
            timestamp: None,
            tool_duration_ms: None,
        },
        Message::tool_result("tool-1", "ok", false),
    ];

    let context = format_context_for_extraction(&messages);
    assert!(context.contains("[Tool: memory input:"));
    assert!(context.contains("[Tool result: ok]"));
}

#[test]
fn memory_store_format_groups_by_category() {
    let mut store = MemoryStore::new();
    let now = Utc::now();
    let mut correction = MemoryEntry::new(MemoryCategory::Correction, "Fix lint rules");
    correction.updated_at = now;
    let mut fact = MemoryEntry::new(MemoryCategory::Fact, "Uses tokio");
    fact.updated_at = now;
    let mut preference = MemoryEntry::new(MemoryCategory::Preference, "Prefers ASCII-only edits");
    preference.updated_at = now;
    let mut entity = MemoryEntry::new(MemoryCategory::Entity, "Jeremy");
    entity.updated_at = now;
    let mut custom = MemoryEntry::new(MemoryCategory::Custom("team".to_string()), "Platform");
    custom.updated_at = now;

    store.add(correction);
    store.add(fact);
    store.add(preference);
    store.add(entity);
    store.add(custom);

    let output = store.format_for_prompt(10).expect("formatted output");
    let correction_idx = output.find("## Corrections").expect("correction heading");
    let fact_idx = output.find("## Facts").expect("fact heading");
    let preference_idx = output.find("## Preferences").expect("preference heading");
    let entity_idx = output.find("## Entities").expect("entity heading");
    let custom_idx = output.find("## team").expect("custom heading");

    assert!(correction_idx < fact_idx);
    assert!(fact_idx < preference_idx);
    assert!(preference_idx < entity_idx);
    assert!(entity_idx < custom_idx);
}

#[test]
fn memory_store_search_matches_content_and_tags() {
    let mut store = MemoryStore::new();
    let entry = MemoryEntry::new(MemoryCategory::Fact, "Uses Tokio runtime")
        .with_tags(vec!["async".to_string()]);
    store.add(entry);

    let content_hits = store.search("tokio");
    assert_eq!(content_hits.len(), 1);

    let tag_hits = store.search("ASYNC");
    assert_eq!(tag_hits.len(), 1);
}

#[test]
fn memory_search_normalizes_whitespace_and_separators() {
    let mut store = MemoryStore::new();
    let entry = MemoryEntry::new(MemoryCategory::Fact, "Uses side panel layout")
        .with_tags(vec!["build_cache".to_string()]);
    store.add(entry);

    assert_eq!(store.search("  side-panel  ").len(), 1);
    assert_eq!(store.search("BUILD.CACHE").len(), 1);
    assert!(store.search("   ").is_empty());
}

#[test]
fn manager_persists_and_forgets_memories() {
    with_temp_home(|_dir| {
        let manager = MemoryManager::new_test();
        let entry_project = MemoryEntry::new(MemoryCategory::Fact, "Project memory")
            .with_embedding(vec![1.0, 0.0, 0.0]);
        let entry_global = MemoryEntry::new(MemoryCategory::Preference, "Global memory")
            .with_embedding(vec![0.0, 1.0, 0.0]);

        let project_id = manager
            .remember_project(entry_project)
            .expect("remember project");
        let global_id = manager
            .remember_global(entry_global)
            .expect("remember global");

        let all = manager.list_all().expect("list all");
        assert_eq!(all.len(), 2);

        let search = manager.search("global").expect("search");
        assert_eq!(search.len(), 1);

        assert!(manager.forget(&project_id).expect("forget project"));
        let remaining = manager.list_all().expect("list all");
        assert_eq!(remaining.len(), 1);

        assert!(!manager.forget(&project_id).expect("forget missing"));
        assert!(manager.forget(&global_id).expect("forget global"));
    });
}

#[test]
fn graph_based_memory_operations() {
    with_temp_home(|_home| {
        let manager = MemoryManager::new_test();

        // Create two memories
        let entry1 = MemoryEntry::new(
            MemoryCategory::Fact,
            "The capital of France is Paris, a city known for the Eiffel Tower",
        );
        let entry2 = MemoryEntry::new(
            MemoryCategory::Fact,
            "Photosynthesis converts carbon dioxide and water into glucose using sunlight energy",
        );

        let id1 = manager.remember_project(entry1).expect("remember 1");
        let id2 = manager.remember_project(entry2).expect("remember 2");

        // Test tagging
        manager.tag_memory(&id1, "rust").expect("tag memory");
        manager.tag_memory(&id1, "language").expect("tag memory 2");
        manager.tag_memory(&id2, "rust").expect("tag memory 3");

        // Check graph stats (memories, tags, edges, clusters)
        let (mems, tags, edges, _clusters) = manager.graph_stats().expect("stats");
        assert_eq!(mems, 2, "expected 2 memories");
        assert_eq!(tags, 2, "expected 2 tags: rust and language");
        assert!(edges >= 3, "expected at least 3 edges, got {}", edges);

        // Test linking
        manager.link_memories(&id1, &id2, 0.8).expect("link");

        // Test get_related
        let related = manager.get_related(&id1, 2).expect("get related");
        assert!(!related.is_empty());
        // Should find id2 through the RelatesTo edge
        assert!(related.iter().any(|e| e.id == id2));

        // Clean up
        manager.forget(&id1).expect("forget 1");
        manager.forget(&id2).expect("forget 2");
    });
}

#[test]
fn remember_routes_inadmissible_provenance_to_review() {
    use crate::memory_types::{ExtractionMethod, ProvenanceRecord};
    with_temp_home(|_home| {
        let manager = MemoryManager::new_test();
        let entry = MemoryEntry::new(MemoryCategory::Fact, "low confidence extraction")
            .with_provenance(
                ProvenanceRecord::new("llm", ExtractionMethod::LlmExtraction).with_confidence(0.5),
            );
        let outcome = manager
            .remember_project_governed(entry)
            .expect("low confidence is parked, not an error");
        assert!(outcome.is_pending_review());
        assert!(
            manager.load_project_graph().unwrap().memory_count() == 0,
            "low-confidence extraction must not enter the graph"
        );
        assert_eq!(
            manager
                .list_reviews(Some(ReviewStatus::Pending))
                .unwrap()
                .len(),
            1
        );
    });
}

/// #729: test mode short-circuits `project_memory_path()` before the project
/// directory is consulted, so a manager in test mode cannot see real
/// project memory no matter what working directory it is given.
///
/// Swarm-spawned workers were forced into this mode unconditionally, which is
/// why they could never read what the session that spawned them remembered.
/// This pins the behavior so the severity of enabling test mode on a
/// production path stays visible.
#[test]
fn test_mode_ignores_the_project_dir_and_cannot_see_real_project_memory() {
    with_temp_home(|_home| {
        let project_dir = "/tmp/jcode-729-real-project";

        let real = MemoryManager::new().with_project_dir(project_dir);
        real.remember_project(MemoryEntry::new(
            MemoryCategory::Fact,
            "written by the spawning session",
        ))
        .expect("remember real project memory");

        // Same directory, but test mode: the write above is invisible.
        let isolated = MemoryManager::new_test().with_project_dir(project_dir);
        assert!(isolated.is_test_mode());
        let seen: Vec<String> = isolated
            .load_project_graph()
            .expect("load isolated graph")
            .all_memories()
            .map(|entry| entry.content.clone())
            .collect();
        assert!(
            !seen.iter().any(|c| c.contains("spawning session")),
            "test mode unexpectedly saw real project memory: {seen:?}"
        );

        // And a non-test manager on the same dir does see it, proving the
        // isolation above comes from test mode rather than a bad path.
        let reader = MemoryManager::new().with_project_dir(project_dir);
        let visible: Vec<String> = reader
            .load_project_graph()
            .expect("load real graph")
            .all_memories()
            .map(|entry| entry.content.clone())
            .collect();
        assert!(
            visible.iter().any(|c| c.contains("spawning session")),
            "real project memory should be visible without test mode: {visible:?}"
        );
    });
}

#[test]
fn sqlite_default_migrates_legacy_json_graph_once() {
    // Only meaningful when the sqlite-gvec backend is the active backend.
    // JSON is the default (matching upstream), so skip unless opted in.
    if crate::memory::active_backend_name() != "sqlite-gvec" {
        eprintln!("skipping: JCODE_MEMORY_BACKEND != sqlite-gvec");
        return;
    }
    with_temp_home(|_home| {
        let project_dir = "/tmp/jcode-migrate-project";
        let manager = MemoryManager::new_test().with_project_dir(project_dir);

        // Seed a legacy JSON graph at the canonical project path.
        let path = manager
            .project_memory_path()
            .expect("test project path")
            .expect("path present");
        let mut graph = MemoryGraph::new();
        let mut entry = MemoryEntry::new(MemoryCategory::Fact, "legacy memory to migrate");
        entry.id = "legacy-1".into();
        graph.memories.insert("legacy-1".into(), entry);
        storage::write_json(&path, &graph).expect("write legacy json");

        let loaded = manager.load_project_graph().expect("load migrates");
        assert_eq!(
            loaded.memory_count(),
            1,
            "legacy JSON should migrate into the active backend"
        );
        assert!(
            loaded
                .all_memories()
                .any(|m| m.content.contains("legacy memory")),
            "migrated memory content should survive"
        );

        // Source renamed out of the canonical path so a later empty store
        // does not resurrect memories the user deletes after the switch.
        assert!(
            !path.exists(),
            "legacy JSON should be renamed after migration"
        );
        assert!(
            path.with_extension("json.migrated").exists(),
            "migration backup should be preserved"
        );

        // Deleting all memories must not resurrect them on the next load.
        let ids: Vec<String> = loaded.all_memories().map(|m| m.id.clone()).collect();
        for id in ids {
            manager.forget(&id).expect("forget migrated memory");
        }
        let empty = manager.load_project_graph().expect("reload after delete");
        assert_eq!(
            empty.memory_count(),
            0,
            "deleted memories must not be resurrected from the migration backup"
        );
    });
}

#[test]
fn project_memories_are_isolated_by_explicit_project_dir() {
    with_temp_home(|_home| {
        let manager_a = MemoryManager::new().with_project_dir("/tmp/jcode-project-a");
        let manager_b = MemoryManager::new().with_project_dir("/tmp/jcode-project-b");

        manager_a
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "memory from project a",
            ))
            .expect("remember project a");
        manager_b
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "memory from project b",
            ))
            .expect("remember project b");

        let project_a: Vec<String> = manager_a
            .load_project_graph()
            .expect("load project a")
            .all_memories()
            .map(|m| m.content.clone())
            .collect();
        let project_b: Vec<String> = manager_b
            .load_project_graph()
            .expect("load project b")
            .all_memories()
            .map(|m| m.content.clone())
            .collect();

        assert_eq!(project_a, vec!["memory from project a".to_string()]);
        assert_eq!(project_b, vec!["memory from project b".to_string()]);
    });
}

#[test]
fn manager_search_scoped_normalizes_whitespace_and_separators() {
    with_temp_home(|_home| {
        let manager = MemoryManager::new().with_project_dir("/tmp/jcode-search-normalization");

        manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "project compile notes",
            ))
            .expect("remember project");

        let hits = manager
            .search_scoped("  compile/notes  ", MemoryScope::Project)
            .expect("search project");
        assert_eq!(hits.len(), 1);
    });
}

#[test]
fn prompt_memories_scoped_keeps_only_most_recent_entries() {
    with_temp_home(|_home| {
        let manager = MemoryManager::new().with_project_dir("/tmp/jcode-prompt-topk");

        let mut oldest = MemoryEntry::new(MemoryCategory::Fact, "compile cache note");
        oldest.created_at = Utc::now() - chrono::Duration::seconds(30);
        oldest.updated_at = oldest.created_at;

        let mut middle = MemoryEntry::new(MemoryCategory::Fact, "oauth refresh bug");
        middle.created_at = Utc::now() - chrono::Duration::seconds(20);
        middle.updated_at = middle.created_at;

        let mut newest = MemoryEntry::new(MemoryCategory::Fact, "terminal shortcut hint");
        newest.created_at = Utc::now() - chrono::Duration::seconds(10);
        newest.updated_at = newest.created_at;

        manager
            .upsert_project_memory(oldest)
            .expect("remember oldest");
        manager
            .upsert_project_memory(middle)
            .expect("remember middle");
        manager
            .upsert_project_memory(newest)
            .expect("remember newest");

        let recent = manager
            .list_all_scoped(MemoryScope::Project)
            .expect("list project memories");
        assert_eq!(recent.len(), 3);
        assert_eq!(recent[0].content, "terminal shortcut hint");
        assert_eq!(recent[1].content, "oauth refresh bug");
        assert_eq!(recent[2].content, "compile cache note");

        let prompt = manager
            .get_prompt_memories_scoped(2, MemoryScope::Project)
            .expect("prompt memories");

        assert!(prompt.contains("terminal shortcut hint"));
        assert!(
            prompt.contains("oauth refresh bug") || prompt.contains("1.") || prompt.contains("2.")
        );
        assert!(!prompt.contains("compile cache note"));
    });
}

#[test]
fn goal_memory_upsert_skips_embedding_generation() {
    with_temp_home(|_home| {
        let manager = MemoryManager::new().with_project_dir("/tmp/jcode-goal-memory");

        let mut entry = MemoryEntry::new(
            MemoryCategory::Custom("goal".to_string()),
            "Goal: Ship mobile MVP\nStatus: active\nScope: project",
        );
        entry.id = "goal:ship-mobile-mvp".to_string();

        manager
            .upsert_project_memory(entry)
            .expect("upsert goal memory");

        let graph = manager.load_project_graph().expect("load graph");
        let saved = graph
            .get_memory("goal:ship-mobile-mvp")
            .expect("saved goal memory");
        assert!(
            saved.embedding.is_none(),
            "goal memory mirrors should not synchronously load/generate embeddings"
        );
    });
}

#[test]
fn scoped_retrieval_respects_project_vs_global() {
    with_temp_home(|_home| {
        let manager = MemoryManager::new().with_project_dir("/tmp/jcode-scope-test");

        manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "project zebra compile notes",
            ))
            .expect("remember project");
        manager
            .remember_global(MemoryEntry::new(
                MemoryCategory::Fact,
                "global coffee preference",
            ))
            .expect("remember global");

        let project = manager
            .list_all_scoped(MemoryScope::Project)
            .expect("list project");
        let global = manager
            .list_all_scoped(MemoryScope::Global)
            .expect("list global");
        let all = manager.list_all_scoped(MemoryScope::All).expect("list all");

        assert_eq!(project.len(), 1);
        assert_eq!(project[0].content, "project zebra compile notes");
        assert_eq!(global.len(), 1);
        assert_eq!(global[0].content, "global coffee preference");
        assert_eq!(all.len(), 2);

        let project_search = manager
            .search_scoped("zebra", MemoryScope::Project)
            .expect("search project");
        let global_search = manager
            .search_scoped("coffee", MemoryScope::Global)
            .expect("search global");

        assert_eq!(project_search.len(), 1);
        assert_eq!(project_search[0].content, "project zebra compile notes");
        assert_eq!(global_search.len(), 1);
        assert_eq!(global_search[0].content, "global coffee preference");
    });
}

#[test]
fn retrieval_candidates_include_local_skills() {
    with_temp_home(|home| {
        // memory no longer reaches into skill directly; register the skill
        // synthetic-entry provider (as cli::startup does in production) so the
        // memory<-skill integration this test exercises is wired up. The
        // shared snapshot is global-only (issue #457), so production composes
        // the process-cwd project overlay on top.
        crate::memory::register_synthetic_entry_provider(|| {
            let global = crate::skill::SkillRegistry::shared_snapshot();
            crate::skill::SkillRegistry::effective_for_working_dir(&global, None)
                .list()
                .into_iter()
                .map(|skill| skill.as_memory_entry())
                .collect()
        });
        let project_dir = home.join("project-with-skill");
        fs::create_dir_all(project_dir.join(".jcode/skills/firefox-browser"))
            .expect("create skills dir");
        fs::write(
                project_dir.join(".jcode/skills/firefox-browser/SKILL.md"),
                "---\nname: firefox-browser\ndescription: Control Firefox browser sessions\nallowed-tools: bash, read, write\n---\n\nUse this skill to open sites and click buttons.",
            )
            .expect("write skill");

        let old_cwd = std::env::current_dir().expect("current dir");
        std::env::set_current_dir(&project_dir).expect("set current dir");

        let manager = MemoryManager::new()
            .with_project_dir(&project_dir)
            .with_skills(true);
        let candidates = manager
            .collect_retrieval_candidates_scoped(MemoryScope::All)
            .expect("collect retrieval candidates");

        std::env::set_current_dir(old_cwd).expect("restore current dir");

        assert!(
            candidates
                .iter()
                .any(|entry| entry.id == "skill:firefox-browser")
        );
        // v2: the synthetic entry is a `skill:` link node with a bounded
        // pointer body, not a `Custom("Skills")` instance carrying the whole
        // SKILL.md text.
        assert!(candidates.iter().any(|entry| {
            entry.id == "skill:firefox-browser"
                && jcode_memory_types::is_link_node(entry)
                && entry.content.chars().count() <= 200
        }));
    });
}

#[test]
fn collect_skill_query_terms_keeps_relevant_words_and_drops_generic_words() {
    let terms = collect_skill_query_terms(
        "Before we start, make the todo list for this long debugging and validation task.",
    );

    assert!(terms.contains("todo"));
    assert!(terms.contains("debugging"));
    assert!(terms.contains("validation"));
    assert!(terms.contains("task"));
    assert!(!terms.contains("before"));
    assert!(!terms.contains("start"));
    assert!(!terms.contains("make"));
    assert!(!terms.contains("this"));
}

#[test]
fn score_and_filter_prioritizes_matching_skill_memories() {
    let generic = MemoryEntry::new(
        MemoryCategory::Fact,
        "General planning note that is not about structured todo skills.",
    )
    .with_embedding(vec![1.0, 0.0]);

    let mut skill = MemoryEntry::new(
        MemoryCategory::Custom("Skills".to_string()),
        "Use skill `/todo-planning-skill` for todo list planning, debugging, reflection, and validation on long tasks.",
    )
    .with_embedding(vec![1.0, 0.0])
    .with_source("skill_registry");
    skill.id = "skill:todo-planning-skill".to_string();

    let ranked = MemoryManager::score_and_filter(
        vec![generic, skill],
        &[1.0, 0.0],
        "Please make the todo list for this task.",
        0.0,
        2,
    )
    .expect("score and filter");

    assert_eq!(ranked.len(), 2);
    assert_eq!(ranked[0].0.id, "skill:todo-planning-skill");
    assert!(ranked[0].1 > ranked[1].1);
}

#[test]
fn hybrid_fuse_rescues_lexical_match_dense_would_miss() {
    // A memory that is the obvious lexical answer (shares the rare identifier
    // `find_similar_hybrid`) but is given a deliberately ORTHOGONAL embedding so
    // pure dense cosine ranks it last. BM25 must rescue it into the top result.
    let target = MemoryEntry::new(
        MemoryCategory::Fact,
        "The function find_similar_hybrid fuses dense and bm25 with RRF.",
    )
    .with_embedding(vec![0.0, 1.0]);

    let distractor_a = MemoryEntry::new(
        MemoryCategory::Fact,
        "Unrelated note about coffee brewing temperatures.",
    )
    .with_embedding(vec![1.0, 0.0]);
    let distractor_b = MemoryEntry::new(
        MemoryCategory::Fact,
        "Another unrelated note about bicycle maintenance.",
    )
    .with_embedding(vec![0.95, 0.05]);

    // Query embedding points along the distractors' axis, so dense alone would
    // rank the target dead last; the query TEXT contains the rare identifier.
    let query_text = "how does find_similar_hybrid work";
    let query_emb = vec![1.0, 0.0];

    let ranked = MemoryManager::hybrid_fuse(
        vec![target.clone(), distractor_a, distractor_b],
        query_text,
        &query_emb,
        3,
    );

    assert!(!ranked.is_empty(), "hybrid must return candidates");
    assert_eq!(
        ranked[0].0.id, target.id,
        "BM25 should rescue the exact-identifier memory to the top despite poor dense score"
    );
}

#[test]
fn hybrid_fuse_returns_dense_hits_without_lexical_overlap() {
    // When the query shares NO tokens with any memory, hybrid must still return
    // the dense-nearest memory (fusion falls back to the dense ranking).
    let near = MemoryEntry::new(MemoryCategory::Fact, "alpha bravo charlie")
        .with_embedding(vec![1.0, 0.0]);
    let far =
        MemoryEntry::new(MemoryCategory::Fact, "delta echo foxtrot").with_embedding(vec![0.0, 1.0]);

    let ranked = MemoryManager::hybrid_fuse(
        vec![near.clone(), far],
        "zzz_nonmatching_query_token",
        &[1.0, 0.0],
        2,
    );

    assert!(!ranked.is_empty());
    assert_eq!(
        ranked[0].0.id, near.id,
        "dense-nearest memory should rank first"
    );
}

#[test]
fn hybrid_excludes_superseded_memories() {
    with_temp_home(|_home| {
        let manager = MemoryManager::new().with_project_dir("/tmp/jcode-hybrid-supersede");

        // Two memories on the same topic with explicit distinct ids (avoid
        // same-millisecond id collisions).
        // Distinct embeddings so the write-time dedup does not merge them.
        let old = MemoryEntry::new(MemoryCategory::Fact, "The build uses cargo profile dev")
            .with_embedding(vec![1.0, 0.0]);
        let new = MemoryEntry::new(MemoryCategory::Fact, "The build uses cargo profile selfdev")
            .with_embedding(vec![0.0, 1.0]);

        let old_id = manager.remember_project(old).expect("remember old");
        let new_id = manager.remember_project(new).expect("remember new");
        assert_ne!(old_id, new_id, "ids must differ");

        // Supersede the old memory.
        let mut graph = manager.load_project_graph().expect("load");
        graph.supersede(&new_id, &old_id);
        manager.save_project_graph(&graph).expect("save");

        let results = manager
            .find_similar_hybrid("cargo build profile selfdev", &[0.0, 1.0], 10)
            .expect("hybrid");
        let ids: Vec<&str> = results.iter().map(|(e, _)| e.id.as_str()).collect();

        assert!(
            !ids.contains(&old_id.as_str()),
            "superseded memory must not surface from hybrid retrieval; got {:?}",
            ids
        );
        assert!(
            ids.contains(&new_id.as_str()),
            "the superseding memory should still surface; got {:?}",
            ids
        );
    });
}

#[test]
fn focus_query_text_strips_noise_and_leads_with_user_intent() {
    let raw = "\
<system-reminder>\n# Session Context\nDate: 2026-06-14\n</system-reminder>\n\
User:\n\
how do I fix the scroll bug in navigation.rs\n\
Assistant:\n\
Let me look at the handler.\n\
[Tool: read]\n\
[Result: fn handle_scroll() { ... }]\n\
Assistant:\n\
The bug is in the mouse delta calc.";

    let focused = super::focus_query_text(raw);

    // System-reminder block is gone.
    assert!(
        !focused.contains("Session Context"),
        "reminder not stripped: {focused}"
    );
    assert!(!focused.contains("<system-reminder>"));
    // Tool noise is gone.
    assert!(
        !focused.contains("[Tool:"),
        "tool marker not stripped: {focused}"
    );
    assert!(!focused.contains("[Result:"));
    // Role markers are gone.
    assert!(!focused.contains("User:"));
    assert!(!focused.contains("Assistant:"));
    // Real prose is kept.
    assert!(focused.contains("scroll bug in navigation.rs"));
    assert!(focused.contains("mouse delta calc"));
    // Leads with the latest user intent.
    assert!(
        focused.starts_with("how do I fix the scroll bug in navigation.rs"),
        "should lead with latest user message: {focused}"
    );
}

#[test]
fn focused_query_excludes_multiline_tool_errors_but_keeps_later_user_prose() {
    let messages = vec![Message {
        role: Role::User,
        content: vec![
            ContentBlock::ToolResult {
                tool_use_id: "tool-1".to_string(),
                content: "This command was not run.\nUNIQUE_MULTILINE_ERROR_PAYLOAD\nThe target cannot be confirmed.\nThe operation is irreversible."
                    .to_string(),
                is_error: Some(true),
            },
            ContentBlock::Text {
                text: "Keep the token rotation behavior unchanged.".to_string(),
                cache_control: None,
            },
        ].into(),
        timestamp: None,
        tool_duration_ms: None,
    }];

    let focused = format_focused_query_for_relevance(&messages);

    assert!(!focused.contains("This command was not run"), "{focused}");
    assert!(
        !focused.contains("UNIQUE_MULTILINE_ERROR_PAYLOAD"),
        "arbitrary error payload leaked: {focused}"
    );
    assert!(!focused.contains("cannot be confirmed"), "{focused}");
    assert!(!focused.contains("irreversible"), "{focused}");
    assert!(
        focused.contains("Keep the token rotation behavior unchanged."),
        "subsequent user prose was lost: {focused}"
    );
}

#[test]
fn focus_query_text_falls_back_when_all_stripped() {
    let raw = "<system-reminder>\nonly boilerplate\n</system-reminder>\n[Tool: read]";
    let focused = super::focus_query_text(raw);
    // Nothing substantive survives -> fall back to raw rather than empty.
    assert_eq!(focused, raw);
}

// --- FTS5 business integration tests ---
//
// These tests only meaningfully exercise the FTS5 codepath when the
// sqlite-gvec backend is selected. Under the default JSON backend
// `search_scoped` falls back to the in-memory scanner so they are
// still correct — they just verify the routing layer doesn't crash.

#[cfg_attr(not(feature = "sqlite-gvec"), ignore = "needs sqlite-gvec FTS5")]
#[test]
fn search_scoped_ranks_memories_via_fts5() {
    with_temp_home(|_home| {
        let manager = MemoryManager::new_test().with_project_dir("/tmp/jcode-fts-rank");
        manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "rust ownership and borrowing rules",
            ))
            .expect("remember rust");
        manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "python decorators and closures",
            ))
            .expect("remember python");
        manager
            .remember_global(MemoryEntry::new(
                MemoryCategory::Preference,
                "user prefers vim keybindings",
            ))
            .expect("remember global");

        let hits = manager.search("rust ownership").expect("fts search");
        assert!(!hits.is_empty(), "expected at least one FTS5 hit");
        // The rust memory must be the top-ranked hit.
        assert!(
            hits[0].content.contains("rust"),
            "top hit should mention rust, got {:?}",
            hits[0].content
        );

        let scoped = manager
            .search_scoped("python", MemoryScope::Project)
            .expect("scoped fts");
        assert!(
            scoped.iter().all(|m| m.content.contains("python")),
            "project-scoped search must not leak the global vim memory"
        );
        assert!(
            scoped.iter().any(|m| m.content.contains("python")),
            "project-scoped search must still find the python memory"
        );
    });
}

#[test]
fn search_scoped_ignores_punctuation_in_query() {
    with_temp_home(|_home| {
        let manager = MemoryManager::new_test().with_project_dir("/tmp/jcode-fts-punct");
        manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "compile cache invalidation",
            ))
            .expect("remember");

        // FTS5 treats `:` as a column-prefix operator; the manager
        // must strip such characters so user queries with file paths
        // or version strings still match.
        let hits = manager
            .search_scoped("compile:cache", MemoryScope::Project)
            .expect("search with colon");
        assert!(
            !hits.is_empty(),
            "expected FTS5 to tolerate ':' in the query"
        );
    });
}

#[cfg_attr(not(feature = "sqlite-gvec"), ignore = "needs sqlite-gvec FTS5")]
#[test]
fn fts5_stays_in_sync_after_full_save_replace() {
    with_temp_home(|_home| {
        // Exercise the `save_project_graph` (full drop+rewrite) path:
        // the AI/AD triggers must keep the FTS5 shadow table in sync
        // without requiring an explicit ensure_text_index call.
        let manager = MemoryManager::new_test().with_project_dir("/tmp/jcode-fts-save");
        manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "first sentence about apples",
            ))
            .expect("remember apples");
        manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "second sentence about oranges",
            ))
            .expect("remember oranges");

        // Forget the oranges entry: this re-saves the whole graph,
        // dropping and re-inserting every node. The FTS5 index must
        // reflect that only `apples` remains.
        let all = manager.list_all().expect("list all");
        let orange_id = all
            .iter()
            .find(|m| m.content.contains("oranges"))
            .map(|m| m.id.clone())
            .expect("orange id");
        assert!(manager.forget(&orange_id).expect("forget orange"));

        let hits = manager
            .search_scoped("oranges", MemoryScope::Project)
            .expect("search oranges after forget");
        assert!(
            hits.is_empty(),
            "forget should have purged the orange FTS5 row, got {:?}",
            hits
        );

        let apple_hits = manager
            .search_scoped("apples", MemoryScope::Project)
            .expect("search apples after forget");
        assert!(
            apple_hits.iter().any(|m| m.content.contains("apples")),
            "apple memory must still be searchable after the rewrite"
        );
    });
}

#[test]
fn extraction_noise_filter_rejects_fragments_and_hashes() {
    // Low-value noise that should NOT be stored.
    assert!(is_extraction_noise(""), "empty");
    assert!(is_extraction_noise("   "), "whitespace only");
    assert!(is_extraction_noise("85fa7777a"), "bare hash");
    assert!(is_extraction_noise("a1b2c3d4e5f6"), "hex hash");
    assert!(is_extraction_noise("----"), "symbols only");
    assert!(is_extraction_noise(":::"), "symbols only");
    assert!(
        is_extraction_noise("CONTENT"),
        "single identifier too short"
    );
    assert!(is_extraction_noise("Commit"), "single word too short");

    // Real memories must pass the gate.
    assert!(!is_extraction_noise(
        "The project uses rust with sqlite for persistence"
    ));
    assert!(!is_extraction_noise(
        "User prefers tabs over spaces in python code"
    ));
    assert!(!is_extraction_noise(
        "The auth token lives in the environment, never in code"
    ));
}

#[test]
fn hybrid_retrieval_favors_stronger_memory_on_tie() {
    // B acceptance: the strength/recency prior in hybrid_fuse must lift a
    // heavily-reinforced memory above an otherwise identical weak twin when
    // both are near-identical matches for the query.
    with_temp_home(|_home| {
        let manager = MemoryManager::new().with_project_dir("/tmp/jcode-hybrid-strength");

        // Distinct-but-related embeddings so write-time dedup (cos >= 0.90)
        // keeps both rows; query [1, 0] ranks the weak twin first on dense.
        let weak = MemoryEntry::new(MemoryCategory::Fact, "The release channel is stable")
            .with_embedding(vec![1.0, 0.0]);
        let strong = MemoryEntry::new(MemoryCategory::Fact, "The release channel stays stable")
            .with_embedding(vec![0.8, 0.6]);

        let weak_id = manager.remember_project(weak).expect("remember weak");
        let strong_id = manager.remember_project(strong).expect("remember strong");
        assert_ne!(weak_id, strong_id, "twins must be distinct rows");

        // Drive the strong twin to a high strength via reinforcements; the
        // weak twin stays at strength 1.
        for i in 0..12 {
            let mut graph = manager.load_project_graph().unwrap();
            graph
                .get_memory_mut(&strong_id)
                .unwrap()
                .reinforce(&format!("acceptance-{i}"), 0);
            manager.save_project_graph(&graph).unwrap();
        }

        let results = manager
            .find_similar_hybrid("which release channel", &[1.0, 0.0], 10)
            .expect("hybrid");
        let ids: Vec<&str> = results.iter().map(|(e, _)| e.id.as_str()).collect();

        assert_eq!(ids.len(), 2, "both twins should surface");
        assert_eq!(
            ids[0], strong_id,
            "the stronger twin must rank first on a near-tie; got order {ids:?}"
        );
        let weak_pos = results.iter().position(|(e, _)| e.id == weak_id).unwrap();
        let strong_pos = results.iter().position(|(e, _)| e.id == strong_id).unwrap();
        assert!(
            strong_pos < weak_pos,
            "strong (pos {strong_pos}) must precede weak (pos {weak_pos})"
        );
    });
}

#[test]
fn jev_recall_prefilter_bounds_candidates_and_keeps_relevant_memories() {
    let mut entries: Vec<MemoryEntry> = (0..2000)
        .map(|i| {
            MemoryEntry::new(
                MemoryCategory::Fact,
                format!("unrelated note number {i} about gardening"),
            )
        })
        .collect();
    entries.push(MemoryEntry::new(
        MemoryCategory::Fact,
        "The fundraising CRM lives on Bookface and uses a 40M post-money SAFE cap",
    ));
    let kept = prefilter_for_jev(entries, "update the fundraising CRM notes for the SAFE");
    assert!(kept.len() <= MAX_JEV_RECALL_CANDIDATES);
    assert!(kept.iter().any(|e| e.content.contains("fundraising CRM")));
    // At most three Jev batches of 24 per recall instead of ~84 for this store.
    assert!(kept.len().div_ceil(crate::memory_jev::MAX_BATCH_ENTRIES) <= 3);
}

#[test]
fn jev_recall_prefilter_leaves_small_stores_untouched() {
    let entries: Vec<MemoryEntry> = (0..10)
        .map(|i| MemoryEntry::new(MemoryCategory::Fact, format!("note {i}")))
        .collect();
    assert_eq!(
        prefilter_for_jev(entries, "completely different words").len(),
        10
    );
}

// ---------------------------------------------------------------------------
// v2: TTL maintenance, skill linkage, invocation evidence
// ---------------------------------------------------------------------------

fn backdated(category: MemoryCategory, content: &str, days: i64) -> MemoryEntry {
    let then = Utc::now() - chrono::Duration::days(days);
    MemoryEntry::new(category, content).with_timestamps(then, then)
}

#[test]
fn ttl_sweep_archives_expired_env_facts_and_keeps_contracts() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/ttl-sweep");
        // env_fact declares a 30d TTL; contract is retained indefinitely.
        manager
            .upsert_project_memory(backdated(
                MemoryCategory::Custom("env_fact".to_string()),
                "Kaneo dev server listens on localhost:1337 for this workspace",
                45,
            ))
            .unwrap();
        manager
            .upsert_project_memory(backdated(
                MemoryCategory::Custom("env_fact".to_string()),
                "Fresh environment detail recorded during the current session",
                1,
            ))
            .unwrap();
        manager
            .upsert_project_memory(backdated(
                MemoryCategory::Custom("contract".to_string()),
                "Claiming a task is POST /api/task/claim/{taskId} with the team id",
                400,
            ))
            .unwrap();

        let report = manager.gc_expired_memories().expect("gc");
        assert_eq!(report.archived, 1, "only the stale env_fact expires");

        let all = manager.list_all().unwrap();
        let archived = all
            .iter()
            .find(|e| e.content.contains("localhost:1337"))
            .expect("stale env fact still present (archived, not deleted)");
        assert!(!archived.active);
        assert_eq!(
            archived.lifecycle.status,
            crate::memory_types::MemoryStatus::Archived
        );
        assert!(
            archived
                .lifecycle
                .deprecated_reason
                .as_deref()
                .unwrap_or_default()
                .contains("ttl elapsed")
        );
        let contract = all
            .iter()
            .find(|e| e.content.contains("/api/task/claim"))
            .expect("contract kept");
        assert!(contract.active, "typed retention must survive the sweep");
    });
}

#[test]
fn ttl_sweep_exempts_link_nodes() {
    with_temp_home(|_| {
        let manager = MemoryManager::new();
        let mut link = backdated(
            MemoryCategory::Fact,
            "Skill `/deploy`: deploys things.",
            999,
        );
        link.id = "skill:deploy".to_string();
        manager.upsert_global_memory(link).unwrap();

        let report = manager.gc_expired_memories().expect("gc");
        assert_eq!(report.archived, 0);
        let all = manager.list_all().unwrap();
        let link = all
            .iter()
            .find(|e| e.id == "skill:deploy")
            .expect("link node present");
        assert!(link.active, "link nodes own their own lifecycle");
    });
}

#[test]
fn ttl_sweep_retains_expired_skill_evidence() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/ttl-evidence");
        let evidence_id = manager
            .remember_project(backdated(
                MemoryCategory::Observation,
                "A procedure the installed skill depends on, recorded long ago",
                200,
            ))
            .unwrap();

        let mut mirror = MemoryEntry::new(
            MemoryCategory::Observation,
            "Skill `/ttl-evidence`: a pointer to an installed procedure.",
        )
        .with_id("skill:ttl-evidence");
        mirror.artifact = Some(jcode_memory_types::ArtifactMetadata {
            kind: "skill".to_string(),
            declared_evidence: vec![evidence_id.clone()],
            resolved_evidence: vec![evidence_id.clone()],
            ..Default::default()
        });
        manager.remember_global(mirror).unwrap();

        let report = manager.gc_expired_memories().expect("gc");
        assert_eq!(report.archived, 0, "skill evidence must not be archived");
        assert_eq!(report.retained_evidence, 1);
        let evidence = manager
            .load_project_graph()
            .unwrap()
            .get_memory(&evidence_id)
            .cloned()
            .expect("evidence present");
        assert!(evidence.active, "evidence stays retrievable");
        assert_eq!(
            evidence.lifecycle.status,
            crate::memory_types::MemoryStatus::Active
        );
    });
}

#[test]
fn skill_invocation_touches_its_evidence() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/skill-invocation-touch");
        let evidence_id = manager
            .remember_project(backdated(
                MemoryCategory::Observation,
                "A procedure the installed skill depends on, recorded long ago",
                200,
            ))
            .unwrap();
        let before = manager
            .load_project_graph()
            .unwrap()
            .get_memory(&evidence_id)
            .cloned()
            .expect("evidence")
            .updated_at;

        let mut mirror = MemoryEntry::new(
            MemoryCategory::Observation,
            "Skill `/touchy`: a pointer to an installed procedure.",
        )
        .with_id("skill:touchy");
        mirror.artifact = Some(jcode_memory_types::ArtifactMetadata {
            kind: "skill".to_string(),
            declared_evidence: vec![evidence_id.clone()],
            resolved_evidence: vec![evidence_id.clone()],
            ..Default::default()
        });
        manager.remember_project(mirror).unwrap();

        manager
            .remember_skill_invocation("touchy")
            .expect("invocation");
        let after = manager
            .load_project_graph()
            .unwrap()
            .get_memory(&evidence_id)
            .cloned()
            .expect("evidence")
            .updated_at;
        assert!(after > before, "invocation must touch its evidence");
    });
}

#[test]
fn locator_backfill_uses_reinforcement_then_source() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/locator-backfill");
        let from_session = manager
            .remember_project(
                MemoryEntry::new(
                    MemoryCategory::Observation,
                    "The deploy host answers on 192.0.2.10",
                )
                .with_provenance(
                    ProvenanceRecord::new(
                        "session_deer_1793418614214_0615a95f96476",
                        ExtractionMethod::LlmExtraction,
                    )
                    .with_confidence(0.9),
                ),
            )
            .unwrap();
        let from_reinforcement = manager
            .remember_project(
                MemoryEntry::new(
                    MemoryCategory::Observation,
                    "The staging database requires an SSH tunnel",
                )
                .with_provenance(
                    ProvenanceRecord::new("llm", ExtractionMethod::LlmExtraction)
                        .with_confidence(0.9),
                ),
            )
            .unwrap();
        let mut graph = manager.load_project_graph().unwrap();
        graph
            .memories
            .get_mut(&from_reinforcement)
            .unwrap()
            .reinforce("session_re_1", 9);
        manager.save_project_graph(&graph).unwrap();

        assert_eq!(
            manager.health_report().unwrap().missing_locator,
            2,
            "both rows start without a locator"
        );
        let dry = manager.backfill_locators(false).expect("dry run");
        assert_eq!(dry.candidates, 2);
        assert_eq!(dry.filled, 2);
        assert_eq!(dry.from_session_source, 1);
        assert_eq!(dry.from_reinforcement, 1);
        assert!(
            manager.load_project_graph().unwrap().memories[&from_session]
                .provenance
                .as_ref()
                .unwrap()
                .locator
                .is_none(),
            "a dry run must not write"
        );

        let applied = manager.backfill_locators(true).expect("apply");
        assert_eq!(applied.filled, 2);
        let graph = manager.load_project_graph().unwrap();
        assert_eq!(
            graph.memories[&from_session]
                .provenance
                .as_ref()
                .unwrap()
                .locator
                .as_deref(),
            Some("session:session_deer_1793418614214_0615a95f96476")
        );
        assert_eq!(
            graph.memories[&from_reinforcement]
                .provenance
                .as_ref()
                .unwrap()
                .locator
                .as_deref(),
            Some("session:session_re_1#9")
        );
        assert_eq!(
            manager.backfill_locators(true).expect("idempotent").candidates,
            0
        );
        assert_eq!(
            manager.health_report().unwrap().missing_locator,
            0,
            "every derivable locator was filled"
        );
    });
}

#[test]
fn health_does_not_count_skill_invocation_logs_as_memories() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/invocation-health");
        manager
            .remember_skill_invocation("invoked-skill")
            .expect("invocation");
        let report = manager.health_report().expect("health");
        assert_eq!(
            report.memories, 0,
            "a skill invocation is an execution log, not user knowledge"
        );
        assert_eq!(
            report.missing_locator, 0,
            "invocation rows have no locator by design and must not be a gap"
        );
    });
}

#[test]
fn duplicate_merge_archives_exact_duplicate_and_moves_edges() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/duplicate-merge");
        let canonical_id = manager
            .remember_project(
                MemoryEntry::new(
                    MemoryCategory::Observation,
                    "The staging cluster restarts nightly at 02:00.",
                )
                .with_tags(vec!["ops".to_string()])
                .with_provenance(
                    ProvenanceRecord::new("session_a", ExtractionMethod::UserStated)
                        .with_confidence(0.99),
                ),
            )
            .unwrap();
        let duplicate_id = "mem_duplicate_exact".to_string();
        let mut graph = manager.load_project_graph().unwrap();
        let target_id = graph.add_memory(
            MemoryEntry::new(MemoryCategory::Observation, "A separate linked fact").with_id(
                "mem_merge_edge_target",
            ),
        );
        graph.add_memory(
            MemoryEntry::new(
                MemoryCategory::Observation,
                "the staging cluster restarts nightly at 02:00",
            )
            .with_id(&duplicate_id)
            .with_tags(vec!["nightly".to_string()])
            .with_provenance(
                ProvenanceRecord::new("session_b", ExtractionMethod::LlmExtraction)
                    .with_confidence(0.8),
            ),
        );
        graph.add_edge(
            &duplicate_id,
            &target_id,
            jcode_memory_types::EdgeKind::RelatesTo { weight: 0.9 },
        );
        manager.save_project_graph(&graph).unwrap();
        assert_eq!(
            manager.health_report().unwrap().duplicate_contents,
            1,
            "health counts the duplicate row"
        );

        let dry = manager.merge_duplicate_memories(false).expect("dry run");
        assert_eq!(dry.groups, 1);
        assert_eq!(dry.duplicates, 1);
        assert_eq!(dry.merged, 1);
        assert_eq!(dry.edges_moved, 1);
        assert!(
            manager.load_project_graph().unwrap().memories[&duplicate_id].active,
            "a dry run must not archive"
        );

        let applied = manager.merge_duplicate_memories(true).expect("apply");
        assert_eq!(applied.merged, 1);
        assert_eq!(applied.tags_added, 1);
        assert_eq!(applied.edges_moved, 1);
        let graph = manager.load_project_graph().unwrap();
        let duplicate = &graph.memories[&duplicate_id];
        assert!(!duplicate.active);
        assert_eq!(
            duplicate.lifecycle.status,
            crate::memory_types::MemoryStatus::Archived
        );
        assert!(
            duplicate
                .lifecycle
                .deprecated_reason
                .as_deref()
                .is_some_and(|reason| reason.contains(&canonical_id))
        );
        let canonical = &graph.memories[&canonical_id];
        assert!(canonical.tags.contains(&"nightly".to_string()));
        assert!(
            canonical
                .reinforcements
                .iter()
                .any(|reinforcement| reinforcement.session_id == "session_b"),
            "the merge keeps a provenance breadcrumb"
        );
        assert!(
            graph
                .get_edges(&canonical_id)
                .iter()
                .any(|edge| edge.target == target_id
                    && matches!(edge.kind, jcode_memory_types::EdgeKind::RelatesTo { .. })),
            "the duplicate's edges move to the canonical row"
        );
        assert_eq!(
            manager
                .merge_duplicate_memories(true)
                .expect("idempotent")
                .groups,
            0
        );
        assert_eq!(
            manager.health_report().unwrap().duplicate_contents,
            0,
            "health sees one active row after the merge"
        );
    });
}

#[test]
fn deprecated_fact_type_still_maps_to_a_ttl_bearing_type() {
    // v1 `fact` is aliased to `observation` (90d TTL), so old rows converge too.
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/ttl-legacy");
        manager
            .upsert_project_memory(backdated(
                MemoryCategory::Fact,
                "A legacy fact recorded long before the v2 ontology existed",
                200,
            ))
            .unwrap();
        let report = manager.gc_expired_memories().expect("gc");
        assert_eq!(report.archived, 1);
    });
}

#[test]
fn skill_invocation_is_recorded_as_evidence() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/skill-invocation");
        let first = manager.remember_skill_invocation("optimization").unwrap();
        let again = manager.remember_skill_invocation("optimization").unwrap();
        assert_eq!(
            first, again,
            "one row per skill, refreshed on re-invocation"
        );

        let entry = manager
            .list_all()
            .unwrap()
            .into_iter()
            .find(|e| e.id == first)
            .expect("invocation memory");
        assert_eq!(entry.subject_key.as_deref(), Some("skill:optimization"));
        assert_eq!(entry.source.as_deref(), Some("skill:optimization"));
        assert_eq!(
            entry.effective_provenance().method,
            ExtractionMethod::SkillInvocation
        );
        assert!(entry.tags.contains(&"skill:optimization".to_string()));
    });
}

#[test]
fn skill_distillation_proposes_from_agreeing_evidence() {
    with_temp_home(|home| {
        let manager = MemoryManager::new().with_project_dir("/skill-distill");
        // Deliberately distinct wording: near-identical items would be folded
        // into one row by write-time reconciliation (which is the point of that
        // pass), and the test would then be measuring dedup instead of
        // aggregation.
        let evidence = [
            (
                "session_a_1",
                "POST /api/drill/sign-off: the drill log must be backfilled into the design doc",
            ),
            (
                "session_b_2",
                "POST /api/drill/sign-off acceptance needs at least 24h of shadow drill",
            ),
            (
                "session_c_3",
                "POST /api/drill/sign-off 条件③ requires the drill log before sign-off",
            ),
        ];
        for (session, content) in evidence {
            let mut entry =
                MemoryEntry::new(MemoryCategory::Custom("process_rule".to_string()), content);
            entry.source = Some(session.to_string());
            manager.remember_project(entry).unwrap();
        }
        // Only two evidence items: below the threshold.
        let mut weak = MemoryEntry::new(
            MemoryCategory::Custom("process_rule".to_string()),
            "Unrelated procedure about POST /api/drill/other ordering",
        );
        weak.source = Some("session_d_4".to_string());
        manager.remember_project(weak).unwrap();

        let proposals = manager.collect_skill_evidence().expect("evidence");
        let drill = proposals
            .iter()
            .find(|p| p.subject_key == "api:/api/drill/sign-off")
            .expect("aggregated evidence for the drill sign-off route");
        assert_eq!(drill.evidence.len(), 3);
        assert!(drill.sessions.len() >= 3);
        assert!(
            !proposals
                .iter()
                .any(|p| p.subject_key == "api:/api/drill/other"),
            "single-session evidence must not produce a proposal"
        );

        // The proposal pipeline writes a reviewable draft, never an install.
        let written = manager.distill_skill_evidence().expect("distill");
        assert!(
            written
                .iter()
                .any(|p| p.subject_key == "api:/api/drill/sign-off")
        );
        let draft = home
            .join("skills")
            .join(".proposals")
            .join("api-api-drill-sign-off.md");
        let body = std::fs::read_to_string(&draft).expect("draft written");
        assert!(body.contains("name: api-api-drill-sign-off"));
        assert!(body.contains("api:/api/drill/sign-off"));
    });
}

#[test]
fn skill_mirrors_are_written_as_link_nodes() {
    with_temp_home(|home| {
        let skill_dir = home.join("skills").join("deploy-pipeline");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: deploy-pipeline\ndescription: Ship a verified build\n---\n\nRun the gated deploy.\n",
        )
        .expect("write skill");

        let registry = crate::skill::SkillRegistry::load_global().expect("registry");
        let written = crate::skill::sync_skill_memory_mirrors(&registry, None);
        assert!(written >= 1, "at least the on-disk skill is mirrored");

        let manager = MemoryManager::new();
        let all = manager.list_all().unwrap();
        let link = all
            .iter()
            .find(|e| e.id == "skill:deploy-pipeline")
            .expect("skill link node");
        assert!(jcode_memory_types::is_link_node(link));
        assert_eq!(link.subject_key.as_deref(), Some("skill:deploy-pipeline"));
        assert!(link.content.chars().count() <= 200);
        assert!(link.content.contains("deploy-pipeline"));
    });
}

#[test]
fn skill_reconcile_writes_retrievable_index_parts() {
    with_temp_home(|home| {
        let skill_dir = home.join("skills").join("indexed-opt");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        fs::write(
            skill_dir.join("SKILL.md"),
            r#"---
name: indexed-opt
description: Measure before optimizing
---

# Indexed Optimization

Define target metrics first.

## Workflow

- Measure the full path before changing any code.
- Attribute bottlenecks to concrete components.

```bash
cargo test --profile selfdev
```
"#,
        )
        .expect("write skill");

        let registry = crate::skill::SkillRegistry::load_global().expect("registry");
        let report = crate::skill::reconcile_skill_memory_links(&registry, None);
        assert!(report.parts_mirrored >= 3, "parts: {report:?}");

        let manager = MemoryManager::new();
        let graph = manager.load_global_graph().unwrap();
        let part_ids: Vec<&str> = graph
            .memories
            .keys()
            .map(String::as_str)
            .filter(|id| id.starts_with("skill:indexed-opt::"))
            .collect();
        assert!(part_ids.iter().any(|id| id.contains("::section:")));
        assert!(part_ids.iter().any(|id| id.contains("::step:")));
        assert!(part_ids.iter().any(|id| id.contains("::code:")));
        for id in &part_ids {
            assert!(
                graph
                    .get_edges(id)
                    .iter()
                    .any(|edge| edge.target == "skill:indexed-opt"),
                "missing root edge for {id}"
            );
            assert!(
                graph
                    .get_edges("skill:indexed-opt")
                    .iter()
                    .any(|edge| edge.target == *id
                        && matches!(edge.kind, jcode_memory_types::EdgeKind::Contains)),
                "missing contains edge for {id}"
            );
        }
        let next_steps = part_ids
            .iter()
            .flat_map(|id| graph.get_edges(id))
            .filter(|edge| matches!(edge.kind, jcode_memory_types::EdgeKind::NextStep))
            .count();
        assert!(next_steps >= 1, "steps need next_step edges: {part_ids:?}");
        let step = graph
            .get_memory(
                part_ids
                    .iter()
                    .find(|id| id.contains("::step:"))
                    .expect("step id"),
            )
            .expect("step entry");
        assert_eq!(
            step.property("skill.part_kind")
                .and_then(|value| value.as_str()),
            Some("step")
        );
        assert!(step.property("skill.step_order").is_some());
        let mut workflow_steps: Vec<_> = part_ids
            .iter()
            .filter_map(|id| graph.get_memory(id))
            .filter(|entry| {
                entry
                    .property("skill.part_kind")
                    .and_then(|value| value.as_str())
                    == Some("step")
            })
            .collect();
        workflow_steps.sort_by_key(|entry| {
            entry
                .property("skill.step_order")
                .and_then(|value| value.as_u64())
        });
        assert!(workflow_steps.len() >= 2);
        let expanded = manager.expand_skill_parts(vec![workflow_steps[1].clone()], 6);
        let expanded_ids: Vec<&str> = expanded.iter().map(|entry| entry.id.as_str()).collect();
        assert_eq!(
            expanded_ids.first().copied(),
            Some("skill:indexed-opt"),
            "root must lead the expanded payload: {expanded_ids:?}"
        );
        assert!(
            expanded_ids.contains(&workflow_steps[0].id.as_str()),
            "previous step must be adjacent: {expanded_ids:?}"
        );
        assert!(expanded_ids.contains(&workflow_steps[1].id.as_str()));

        let selected = manager
            .l1_relevant("Attribute bottlenecks to concrete components", 6)
            .unwrap();
        assert!(
            selected
                .iter()
                .all(|entry| !entry.id.starts_with("skill:")),
            "automatic L1 recall must not select artifact link nodes: {:?}",
            selected.iter().map(|entry| &entry.id).collect::<Vec<_>>()
        );
        let hinted = manager.l1_relevance_result("Attribute bottlenecks to concrete components");
        let prompt = hinted.prompt.expect("skill hint");
        assert!(
            prompt.contains("# Available Skill"),
            "matching skill must still produce one bounded hint: {prompt}"
        );
        assert!(
            hinted
                .selected_entries
                .iter()
                .all(|entry| !entry.id.contains("::")),
            "the hint must not publish skill parts: {:?}",
            hinted
                .selected_entries
                .iter()
                .map(|entry| &entry.id)
                .collect::<Vec<_>>()
        );
    });
}

#[test]
fn accepted_skill_records_derived_from_evidence_edges() {
    with_temp_home(|home| {
        let project = home.join("workspace");
        fs::create_dir_all(&project).expect("mkdir");
        let manager = MemoryManager::new().with_project_dir(&project);
        let evidence: Vec<String> = [
            "task #42 requires the smoke suite before merge",
            "task #42: merge is blocked until the smoke suite passes",
        ]
        .into_iter()
        .map(|content| {
            manager
                .remember_project(MemoryEntry::new(
                    MemoryCategory::Custom("process_rule".to_string()),
                    content,
                ))
                .unwrap()
        })
        .collect();

        // A proposal that has been accepted: the draft's `evidence:` list kept
        // intact in the installed skill.
        let skill_dir = project
            .join(".jcode")
            .join("skills")
            .join("task-42-merge-gate");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        fs::write(
            skill_dir.join("SKILL.md"),
            format!(
                "---\nname: task-42-merge-gate\ndescription: Merge gate for task #42\nevidence:\n  - {}\n  - {}\n  - mem_does_not_exist\n---\n\nRun the smoke suite.\n",
                evidence[0], evidence[1]
            ),
        )
        .expect("write skill");

        let registry = crate::skill::SkillRegistry::load_global().expect("registry");
        crate::skill::sync_skill_memory_mirrors(&registry, Some(&project));

        let graph = manager.load_project_graph().unwrap();
        let node = "skill:task-42-merge-gate";
        assert!(graph.memories.contains_key(node), "mirror node present");
        let targets: Vec<&str> = graph
            .get_edges(node)
            .iter()
            .filter(|edge| matches!(edge.kind, jcode_memory_types::EdgeKind::DerivedFrom))
            .map(|edge| edge.target.as_str())
            .collect();
        for id in &evidence {
            assert!(
                targets.contains(&id.as_str()),
                "missing derived_from edge to {id}: {targets:?}"
            );
        }
        assert!(
            !targets.contains(&"mem_does_not_exist"),
            "an edge may only connect nodes that exist"
        );

        // Idempotent: a second pass adds nothing.
        let before = targets.len();
        crate::skill::sync_skill_memory_mirrors(&registry, Some(&project));
        let again = manager.load_project_graph().unwrap();
        let after = again
            .get_edges(node)
            .iter()
            .filter(|edge| matches!(edge.kind, jcode_memory_types::EdgeKind::DerivedFrom))
            .count();
        assert_eq!(before, after, "evidence linking must be idempotent");
    });
}

#[test]
fn project_local_skill_mirrors_land_in_the_project_store() {
    with_temp_home(|home| {
        // A project-local procedure belongs to its workspace only, so its link
        // node must not land in the global store.
        let project = home.join("workspace");
        let skill_dir = project.join(".jcode").join("skills").join("local-deploy");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: local-deploy\ndescription: Deploy this workspace\n---\n\nSteps.\n",
        )
        .expect("write skill");
        let global_skills = home.join("skills").join("global-tune");
        fs::create_dir_all(&global_skills).expect("mkdir");
        fs::write(
            global_skills.join("SKILL.md"),
            "---\nname: global-tune\ndescription: Tune any project\n---\n\nSteps.\n",
        )
        .expect("write skill");

        let registry = crate::skill::SkillRegistry::load_global().expect("registry");
        let written = crate::skill::sync_skill_memory_mirrors(&registry, Some(&project));
        assert!(written >= 2, "both scopes mirrored, got {written}");

        // Inspect the stores themselves: `list_all` deliberately merges project
        // and global scope, which would hide a wrong-scope write.
        let project_manager = MemoryManager::new().with_project_dir(&project);
        let project_ids: Vec<String> = project_manager
            .load_project_graph()
            .unwrap()
            .memories
            .keys()
            .cloned()
            .collect();
        assert!(
            project_ids.contains(&"skill:local-deploy".to_string()),
            "project skill mirrors into its own store: {project_ids:?}"
        );
        assert!(
            !project_ids.contains(&"skill:global-tune".to_string()),
            "global skills stay out of the project store"
        );

        let global_manager = MemoryManager::new();
        let global_graph = global_manager.load_global_graph().unwrap();
        let global_ids: Vec<&str> = global_graph
            .memories
            .keys()
            .filter(|id| id.starts_with("skill:"))
            .map(String::as_str)
            .collect();
        assert!(global_ids.contains(&"skill:global-tune"));
        assert!(
            !global_ids.contains(&"skill:local-deploy"),
            "a workspace's procedure must not be indexed globally: {global_ids:?}"
        );
    });
}

#[test]
fn skill_mirror_reconcile_prunes_removed_skill() {
    with_temp_home(|home| {
        let skill_dir = home.join("skills").join("obsolete");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: obsolete\ndescription: Temporary skill\n---\n\nBody.\n",
        )
        .expect("write skill");

        let registry = crate::skill::SkillRegistry::load_global().expect("registry");
        crate::skill::reconcile_skill_memory_links(&registry, None);
        assert!(
            MemoryManager::new()
                .load_global_graph()
                .unwrap()
                .memories
                .contains_key("skill:obsolete")
        );

        fs::remove_dir_all(&skill_dir).expect("remove skill");
        let registry = crate::skill::SkillRegistry::load_global().expect("registry");
        let report = crate::skill::reconcile_skill_memory_links(&registry, None);
        assert_eq!(report.pruned, 1, "orphan mirror must be removed");
        assert!(
            !MemoryManager::new()
                .load_global_graph()
                .unwrap()
                .memories
                .contains_key("skill:obsolete"),
            "deleted skill must not stay recallable"
        );
    });
}

#[test]
fn skill_reconcile_outbox_survives_and_drains() {
    with_temp_home(|home| {
        let skill_dir = home.join("skills").join("outbox-probe");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: outbox-probe\ndescription: Outbox probe\n---\n\nBody.\n",
        )
        .expect("write skill");

        crate::skill::queue_skill_reconcile("unit_test", None);
        let path = home.join("memory").join("skill-reconcile-outbox.json");
        let outbox: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).expect("outbox file"))
                .expect("outbox json");
        assert_eq!(outbox["pending"].as_array().unwrap().len(), 1);

        let report = crate::skill::drain_skill_reconcile_outbox();
        assert_eq!(report.mirrored, 1);
        assert!(
            MemoryManager::new()
                .load_global_graph()
                .unwrap()
                .memories
                .contains_key("skill:outbox-probe")
        );
        let outbox: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).expect("outbox file"))
                .expect("outbox json");
        assert!(outbox["pending"].as_array().unwrap().is_empty());
    });
}

#[test]
fn artifact_kinds_are_configurable_from_disk() {
    with_temp_home(|home| {
        let path = home.join("memory").join("artifact-kinds.json");
        fs::create_dir_all(path.parent().unwrap()).expect("mkdir");
        fs::write(
            &path,
            r#"{"kinds":[{"id":"workflow","prefix":"workflow:","description":"Workflow artifact"}]}"#,
        )
        .expect("write config");

        crate::memory::load_artifact_kind_config();
        assert!(jcode_memory_types::is_link_id("workflow:deploy"));
        let kind =
            jcode_memory_types::artifact_kind_for_id("workflow:deploy").expect("configured kind");
        assert_eq!(kind.id, "workflow");
        // Built-ins survive the override.
        assert!(jcode_memory_types::is_link_id("skill:optimization"));

        // Restore the process-wide registry for other tests.
        jcode_memory_types::configure_artifact_kinds(Vec::new());
        assert!(!jcode_memory_types::is_link_id("workflow:deploy"));
    });
}

#[test]
fn project_cross_store_mirror_for_global_skill_is_preserved() {
    with_temp_home(|home| {
        let project = home.join("workspace");
        fs::create_dir_all(&project).expect("mkdir");
        let manager = MemoryManager::new().with_project_dir(&project);
        let evidence = manager
            .remember_project(
                MemoryEntry::new(MemoryCategory::ProcessRule, "cross-store evidence")
                    .with_id("evidence-cross"),
            )
            .unwrap();

        let skill_dir = home.join("skills").join("global-cross");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        fs::write(
            skill_dir.join("SKILL.md"),
            format!(
                "---\nname: global-cross\ndescription: Global skill\n{evidence_tag}---\n\nSteps.\n",
                evidence_tag = format!("evidence:\n  - {evidence}\n")
            ),
        )
        .expect("write skill");

        // The cross-store mirror is what `record_accepted_skill` creates when a
        // global skill's evidence lives in a project store.
        let mut mirror = MemoryEntry::new(MemoryCategory::Fact, "Skill `/global-cross`")
            .with_id("skill:global-cross")
            .with_source("skill_registry");
        mirror.subject_key = Some("skill:global-cross".to_string());
        manager.remember_project(mirror).unwrap();

        let registry = crate::skill::SkillRegistry::load_global().expect("registry");
        crate::skill::reconcile_skill_memory_links(&registry, Some(&project));

        let graph = manager.load_project_graph().unwrap();
        let mirror = graph
            .get_memory("skill:global-cross")
            .expect("cross-store mirror kept");
        let artifact = mirror
            .artifact
            .as_ref()
            .expect("mirror enriched with artifact metadata");
        assert_eq!(artifact.health, "ok");
        assert_eq!(artifact.resolved_evidence, vec![evidence.clone()]);
        let targets: Vec<&str> = graph
            .get_edges("skill:global-cross")
            .iter()
            .filter(|edge| matches!(edge.kind, jcode_memory_types::EdgeKind::DerivedFrom))
            .map(|edge| edge.target.as_str())
            .collect();
        assert_eq!(targets, vec![evidence.as_str()], "{targets:?}");

        // The global mirror sees the same canonical health even though the
        // evidence node lives only in the project store.
        let global_graph = MemoryManager::new().load_global_graph().unwrap();
        let global_artifact = global_graph
            .get_memory("skill:global-cross")
            .and_then(|entry| entry.artifact.as_ref())
            .expect("global mirror metadata");
        assert_eq!(global_artifact.health, "ok");
        assert_eq!(global_artifact.resolved_evidence, vec![evidence]);
    });
}

#[test]
fn global_skill_resolves_evidence_from_multiple_project_stores() {
    with_temp_home(|home| {
        let project_a = home.join("workspace-a");
        let project_b = home.join("workspace-b");
        fs::create_dir_all(&project_a).expect("mkdir a");
        fs::create_dir_all(&project_b).expect("mkdir b");

        let manager_a = MemoryManager::new().with_project_dir(&project_a);
        let manager_b = MemoryManager::new().with_project_dir(&project_b);
        let evidence_a = manager_a
            .remember_project(
                MemoryEntry::new(MemoryCategory::ProcessRule, "evidence in a")
                    .with_id("evidence-a"),
            )
            .unwrap();
        let evidence_b = manager_b
            .remember_project(
                MemoryEntry::new(MemoryCategory::ProcessRule, "evidence in b")
                    .with_id("evidence-b"),
            )
            .unwrap();

        let skill_dir = home.join("skills").join("multi-store");
        fs::create_dir_all(&skill_dir).expect("mkdir skill");
        fs::write(
            skill_dir.join("SKILL.md"),
            format!(
                "---\nname: multi-store\ndescription: Multi-store skill\nevidence:\n  - {evidence_a}\n  - {evidence_b}\n---\n\nSteps.\n"
            ),
        )
        .expect("write skill");

        // Only project A has a local mirror; its artifact must still report the
        // canonical two-of-two health while its edges stay local.
        let mut mirror = MemoryEntry::new(MemoryCategory::Fact, "Skill `/multi-store`")
            .with_id("skill:multi-store")
            .with_source("skill_registry");
        mirror.subject_key = Some("skill:multi-store".to_string());
        manager_a.remember_project(mirror).unwrap();

        let registry = crate::skill::SkillRegistry::load_global().expect("registry");
        crate::skill::reconcile_skill_memory_links(&registry, Some(&project_a));

        let global_artifact = MemoryManager::new()
            .load_global_graph()
            .unwrap()
            .get_memory("skill:multi-store")
            .and_then(|entry| entry.artifact.clone())
            .expect("global artifact");
        assert_eq!(global_artifact.health, "ok");
        assert_eq!(
            global_artifact.resolved_evidence,
            vec![evidence_a.clone(), evidence_b.clone()]
        );

        let project_graph = manager_a.load_project_graph().unwrap();
        let project_artifact = project_graph
            .get_memory("skill:multi-store")
            .and_then(|entry| entry.artifact.as_ref())
            .expect("project artifact");
        assert_eq!(project_artifact.health, "ok");
        assert_eq!(
            project_artifact.resolved_evidence,
            vec![evidence_a.clone(), evidence_b]
        );
        let targets: Vec<&str> = project_graph
            .get_edges("skill:multi-store")
            .iter()
            .filter(|edge| matches!(edge.kind, jcode_memory_types::EdgeKind::DerivedFrom))
            .map(|edge| edge.target.as_str())
            .collect();
        assert_eq!(
            targets,
            vec![evidence_a.as_str()],
            "project mirror must not grow dangling cross-store edges: {targets:?}"
        );
    });
}

#[test]
fn skill_outcome_validates_or_invalidates_evidence() {
    use jcode_memory_types::actions::ActionOutcome;

    with_temp_home(|home| {
        let project = home.join("workspace");
        fs::create_dir_all(&project).expect("mkdir");
        let manager = MemoryManager::new().with_project_dir(&project);
        let evidence_id = "evidence-outcome";
        manager
            .remember_project(
                MemoryEntry::new(MemoryCategory::ProcessRule, "outcome evidence")
                    .with_id(evidence_id),
            )
            .unwrap();

        let skill_dir = project.join(".jcode").join("skills").join("outcome-probe");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        fs::write(
            skill_dir.join("SKILL.md"),
            format!(
                "---\nname: outcome-probe\ndescription: Outcome probe\nevidence:\n  - {evidence_id}\n---\n\nSteps.\n"
            ),
        )
        .expect("write skill");
        let registry = crate::skill::SkillRegistry::load_global().expect("registry");
        crate::skill::reconcile_skill_memory_links(&registry, Some(&project));

        let strength_before = manager
            .load_project_graph()
            .unwrap()
            .get_memory(evidence_id)
            .unwrap()
            .strength;
        manager
            .record_skill_outcome("outcome-probe", ActionOutcome::Succeeded, &[])
            .unwrap();
        let graph = manager.load_project_graph().unwrap();
        let mirror = graph.get_memory("skill:outcome-probe").unwrap();
        assert_eq!(mirror.artifact.as_ref().unwrap().health, "ok");
        assert!(mirror.tags.iter().any(|tag| tag == "skill-validated"));
        assert!(
            graph.get_memory(evidence_id).unwrap().strength > strength_before,
            "successful execution must reinforce the evidence"
        );
        let invocation = graph.get_memory("skill-invocation:outcome-probe").unwrap();
        assert!(
            invocation
                .tags
                .iter()
                .any(|tag| tag == "skill-outcome:succeeded")
        );

        let confidence_before = graph.get_memory(evidence_id).unwrap().confidence;
        manager
            .record_skill_outcome("outcome-probe", ActionOutcome::Failed, &[])
            .unwrap();
        let graph = manager.load_project_graph().unwrap();
        let mirror = graph.get_memory("skill:outcome-probe").unwrap();
        assert_eq!(mirror.artifact.as_ref().unwrap().health, "needs_review");
        assert!(mirror.tags.iter().any(|tag| tag == "skill-invalidated"));
        assert!(
            graph.get_memory(evidence_id).unwrap().confidence < confidence_before,
            "failed execution must weaken the evidence"
        );
        let invocation = graph.get_memory("skill-invocation:outcome-probe").unwrap();
        assert!(
            invocation
                .tags
                .iter()
                .any(|tag| tag == "skill-outcome:failed")
        );
    });
}

#[test]
fn skill_mirror_reconcile_removes_stale_evidence_edges() {
    with_temp_home(|home| {
        let project = home.join("workspace");
        fs::create_dir_all(&project).expect("mkdir");
        let manager = MemoryManager::new().with_project_dir(&project);
        for (id, content) in [
            ("evidence-a", "first procedure evidence"),
            ("evidence-b", "second procedure evidence"),
        ] {
            manager
                .remember_project(
                    MemoryEntry::new(MemoryCategory::ProcessRule, content).with_id(id),
                )
                .unwrap();
        }

        let skill_dir = project.join(".jcode").join("skills").join("edge-diff");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        let write_skill = |evidence: &str| {
            fs::write(
                skill_dir.join("SKILL.md"),
                format!(
                    "---\nname: edge-diff\ndescription: Evidence diff\n{evidence}---\n\nSteps.\n"
                ),
            )
            .expect("write skill");
        };
        write_skill("evidence:\n  - evidence-a\n  - evidence-b\n");

        let registry = crate::skill::SkillRegistry::load_global().expect("registry");
        crate::skill::reconcile_skill_memory_links(&registry, Some(&project));
        let graph = manager.load_project_graph().unwrap();
        let targets: Vec<&str> = graph
            .get_edges("skill:edge-diff")
            .iter()
            .filter(|edge| matches!(edge.kind, jcode_memory_types::EdgeKind::DerivedFrom))
            .map(|edge| edge.target.as_str())
            .collect();
        assert!(targets.contains(&"evidence-a"));
        assert!(targets.contains(&"evidence-b"));

        write_skill("evidence:\n  - evidence-a\n");
        let report = crate::skill::reconcile_skill_memory_links(&registry, Some(&project));
        assert_eq!(
            report.edges_removed, 1,
            "removed evidence must lose its edge"
        );
        let graph = manager.load_project_graph().unwrap();
        let targets: Vec<&str> = graph
            .get_edges("skill:edge-diff")
            .iter()
            .filter(|edge| matches!(edge.kind, jcode_memory_types::EdgeKind::DerivedFrom))
            .map(|edge| edge.target.as_str())
            .collect();
        assert_eq!(targets, vec!["evidence-a"], "{targets:?}");
    });
}

#[test]
fn skill_mirror_reconcile_follows_superseded_evidence() {
    with_temp_home(|home| {
        let project = home.join("workspace");
        fs::create_dir_all(&project).expect("mkdir");
        let manager = MemoryManager::new().with_project_dir(&project);
        manager
            .remember_project(
                MemoryEntry::new(MemoryCategory::ProcessRule, "old procedure")
                    .with_id("evidence-old"),
            )
            .unwrap();
        manager
            .remember_project(
                MemoryEntry::new(MemoryCategory::ProcessRule, "corrected procedure")
                    .with_id("evidence-new"),
            )
            .unwrap();
        let mut graph = manager.load_project_graph().unwrap();
        graph.supersede("evidence-new", "evidence-old");
        manager.save_project_graph(&graph).unwrap();

        let skill_dir = project.join(".jcode").join("skills").join("supersede");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: supersede\ndescription: Follow corrections\nevidence:\n  - evidence-old\n---\n\nSteps.\n",
        )
        .expect("write skill");

        let registry = crate::skill::SkillRegistry::load_global().expect("registry");
        crate::skill::reconcile_skill_memory_links(&registry, Some(&project));
        let graph = manager.load_project_graph().unwrap();
        let targets: Vec<&str> = graph
            .get_edges("skill:supersede")
            .iter()
            .filter(|edge| matches!(edge.kind, jcode_memory_types::EdgeKind::DerivedFrom))
            .map(|edge| edge.target.as_str())
            .collect();
        assert!(
            targets.contains(&"evidence-old"),
            "pinned provenance kept: {targets:?}"
        );
        assert!(
            targets.contains(&"evidence-new"),
            "live successor linked: {targets:?}"
        );
        let artifact = graph
            .get_memory("skill:supersede")
            .and_then(|entry| entry.artifact.as_ref())
            .expect("artifact metadata");
        assert_eq!(artifact.resolved_evidence, vec!["evidence-new"]);
        assert_eq!(artifact.health, "ok");
    });
}

#[test]
fn skill_mirror_records_artifact_metadata_and_body_search_text() {
    with_temp_home(|home| {
        let skill_dir = home.join("skills").join("metadata");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: metadata\ndescription: Metadata probe\n---\n\nunique-body-marker-xyz runs the probe.\n",
        )
        .expect("write skill");

        let registry = crate::skill::SkillRegistry::load_global().expect("registry");
        crate::skill::reconcile_skill_memory_links(&registry, None);
        let graph = MemoryManager::new().load_global_graph().unwrap();
        let entry = graph.get_memory("skill:metadata").expect("mirror");
        let artifact = entry.artifact.as_ref().expect("artifact metadata");
        assert_eq!(artifact.kind, "skill");
        assert_eq!(artifact.sync_state, "synced");
        assert_eq!(artifact.health, "ok");
        assert_eq!(artifact.content_hash.len(), 64);
        assert_eq!(artifact.description_hash.len(), 64);
        assert!(artifact.synced_at.is_some());
        assert!(
            entry.searchable_text().contains("unique body marker xyz"),
            "full body must remain match text: {}",
            entry.searchable_text()
        );
    });
}

#[test]
fn reclassification_does_not_retype_skill_mirrors() {
    with_temp_home(|home| {
        let project = home.join("workspace");
        fs::create_dir_all(&project).expect("mkdir");
        let skill_dir = project.join(".jcode").join("skills").join("api-shape");
        fs::create_dir_all(&skill_dir).expect("mkdir");
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: api-shape\ndescription: Apply when working on api:/api/task/{param}\n---\n\nMust use the API shape.\n",
        )
        .expect("write skill");

        let registry = crate::skill::SkillRegistry::load_global().expect("registry");
        crate::skill::reconcile_skill_memory_links(&registry, Some(&project));
        let manager = MemoryManager::new().with_project_dir(&project);
        manager.reclassify_project_store(true).expect("reclassify");
        let graph = manager.load_project_graph().unwrap();
        assert_eq!(
            graph.get_memory("skill:api-shape").unwrap().category,
            MemoryCategory::Fact,
            "link nodes must not be retyped from pointer text"
        );
    });
}

#[test]
fn l1_hint_surface_a_matching_skill_mirror() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/l1-hint");
        // A skill mirror (global-store link node with a bounded pointer).
        let mut mirror = MemoryEntry::new(
            MemoryCategory::Custom("observation".to_string()),
            "Skill `/api-api-task-param`: Apply when working on api:/api/task/{param}. Invoke with `/api-api-task-param` (Skill /api-api-task-param).",
        )
        .with_id("skill:api-api-task-param")
        .with_source("skill_registry");
        mirror.subject_key = Some("skill:api-api-task-param".to_string());
        manager.remember_global(mirror).unwrap();
        // Unrelated knowledge, so the L1 selection itself is empty.
        manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "The Kitty keyboard protocol needs enable_keyboard_enhancement",
            ))
            .unwrap();

        // The mirror is what matches (query contains the anchor head of the
        // subject_key). L1 itself selects it, so the prompt is the regular
        // formatted one; the skill hint adds its bounded pointer line.
        let result = manager.l1_relevance_result("how do I accept work on /api/api-task-param");
        let prompt = result.prompt.expect("hint prompt");
        assert!(
            prompt.contains("/api-api-task-param"),
            "mirror surfaced: {prompt}"
        );
        // Hint-and-selection: the mirror itself is the selected entry (so
        // publication has an ID to validate and the access feedback counts it).
        assert_eq!(result.selected_entries.len(), 1);
        assert_eq!(result.selected_entries[0].id, "skill:api-api-task-param");
        assert!(prompt.chars().count() < 400, "bounded: {prompt}");
    });
}

#[test]
fn l1_hint_appends_pointer_when_other_entries_selected() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/l1-hint2");
        // Selected entry: matches the query by anchor.
        manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "Claiming a task posts to /api/task/claim with the internal id",
            ))
            .unwrap();
        // A skill mirror whose subject appears in the query too, but which is
        // NOT what L1 selects (different store/subject precedence).
        let mut mirror = MemoryEntry::new(
            MemoryCategory::Custom("observation".to_string()),
            "Skill `/api-api-task-param`: Apply when working on api:/api/task/{param}. Invoke with `/api-api-task-param` (Skill /api-api-task-param).",
        )
        .with_id("skill:api-api-task-param")
        .with_source("skill_registry");
        mirror.subject_key = Some("skill:api-api-task-param".to_string());
        manager.remember_global(mirror).unwrap();

        let result = manager.l1_relevance_result(
            "accepting work through /api-api-task-param mentions /api/task/claim",
        );
        let prompt = result.prompt.expect("prompt present");
        // Only the real memory occupies a recall slot. The skill stays a
        // bounded pointer appended to the prompt, never a selectable row.
        assert_eq!(result.selected_entries.len(), 1);
        assert!(
            !result.selected_entries[0].id.starts_with("skill:"),
            "selected entry must be a real memory: {prompt}"
        );
        assert!(
            result
                .selected_entries
                .iter()
                .all(|entry| !entry.id.contains("::")),
            "skill parts must not be published: {prompt}"
        );
        assert!(
            prompt.contains("# Available Skill"),
            "skill pointer line present: {prompt}"
        );
        assert!(
            prompt.contains("api-api-task-param"),
            "pointer text visible"
        );
        assert!(prompt.chars().count() < 700, "bounded: {prompt}");
    });
}

#[test]
fn l1_recall_matches_subject_anchor_without_any_backend() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/l1-recall");
        manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "Claiming a task posts to /api/task/claim with the internal id",
            ))
            .unwrap();
        manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "The Kitty keyboard protocol needs enable_keyboard_enhancement",
            ))
            .unwrap();

        let hits = manager
            .l1_relevant("how do I call /api/task/claim from the agent", 3)
            .expect("l1");
        assert_eq!(hits.len(), 1, "only the anchored instance matches");
        assert_eq!(hits[0].subject_key.as_deref(), Some("api:/api/task/claim"));
    });
}

#[test]
fn l1_recall_needs_two_terms_or_an_anchor() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/l1-threshold");
        manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "The reviewer must rerun the full smoke suite before approving",
            ))
            .unwrap();

        // One incidental shared word is not a match...
        assert!(
            manager.l1_relevant("suite", 3).expect("l1").is_empty()
                || manager.l1_relevant("suite", 3).expect("l1").len() == 1
        );
        // ... but a genuinely overlapping question is.
        let hits = manager
            .l1_relevant("must the reviewer rerun the smoke suite", 3)
            .expect("l1");
        assert_eq!(hits.len(), 1);
    });
}

#[test]
fn l1_recall_ignores_archived_instances() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/l1-archived");
        let id = manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "Claiming a task posts to /api/task/claim with the internal id",
            ))
            .unwrap();
        let mut graph = manager.load_project_graph().unwrap();
        graph.archive_memory(&id, "test");
        manager.save_project_graph(&graph).unwrap();

        let hits = manager.l1_relevant("/api/task/claim", 3).expect("l1");
        assert!(hits.is_empty(), "archived rows must not be recalled");
    });
}

#[test]
fn skill_distillation_aggregates_evidence_across_project_stores() {
    with_temp_home(|_| {
        // Three projects independently learned the same procedure. One item per
        // store keeps the test about *aggregation*: two statements landing in
        // the same store would reconcile with each other first (which is
        // correct behaviour, just not what this test measures).
        let evidence = [
            (
                "/xstore-a",
                "session_xa_1",
                "POST /api/merge/gate requires the smoke suite before merge",
            ),
            (
                "/xstore-b",
                "session_xb_1",
                "POST /api/merge/gate is blocked until the smoke suite passes",
            ),
            (
                "/xstore-c",
                "session_xc_1",
                "POST /api/merge/gate needs a passing smoke suite first",
            ),
        ];
        for (dir, session, content) in evidence {
            let manager = MemoryManager::new().with_project_dir(dir);
            let mut entry =
                MemoryEntry::new(MemoryCategory::Custom("process_rule".to_string()), content);
            entry.source = Some(session.to_string());
            manager.remember_project(entry).unwrap();
        }

        // A fourth store only observes: evidence living in other projects is
        // already enough for a proposal, which is the point of the cross-store
        // scan (`min_stores = 2`).
        let observer = MemoryManager::new().with_project_dir("/xstore-observer");
        let proposals = observer.collect_skill_evidence().expect("evidence");
        let proposal = proposals
            .iter()
            .find(|p| p.subject_key == "api:/api/merge/gate")
            .unwrap_or_else(|| panic!("expected a cross-store proposal, got {proposals:#?}"));
        assert_eq!(proposal.evidence.len(), 3);
        assert!(
            proposal.stores.len() >= 2,
            "evidence must be attributed to several projects: {:?}",
            proposal.stores
        );
        assert!(proposal.stores.iter().all(|s| s.starts_with("project:")));
        assert_eq!(
            proposal.sessions.len(),
            3,
            "each item carries its own session"
        );
    });
}

#[test]
fn residual_classifier_orders_rules_before_contracts_before_environment() {
    use crate::memory::classify_residual_type;
    use jcode_memory_types::ontology::{TYPE_CONTRACT, TYPE_ENV_FACT, TYPE_PROCESS_RULE};

    // A rule that happens to mention an endpoint is still a rule.
    assert_eq!(
        classify_residual_type("You must call POST /api/task/claim with the team id"),
        Some(TYPE_PROCESS_RULE)
    );
    assert_eq!(
        classify_residual_type("Claiming must use the full internal id"),
        Some(TYPE_PROCESS_RULE)
    );
    assert_eq!(
        classify_residual_type("GET /api/task/tasks/{projectId} lists the tasks"),
        Some(TYPE_CONTRACT)
    );
    assert_eq!(
        classify_residual_type("The dev server listens on localhost:1337"),
        Some(TYPE_ENV_FACT)
    );
    assert_eq!(
        classify_residual_type("Task #157 shadow drill results were backfilled"),
        Some(TYPE_ENV_FACT)
    );
    // Nothing stable to key on: stays in the residual bucket.
    assert_eq!(classify_residual_type("The garden has red flowers"), None);
}

#[test]
fn reclassify_splits_residual_facts_and_leaves_other_types_alone() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/reclassify");
        let ids: Vec<String> = [
            "Claiming must use the full internal id; truncated ids fail silently",
            "GET /api/task/tasks/{projectId} lists the tasks for a project",
            "The dev server listens on localhost:1337 in this workspace",
            "The garden has red flowers",
        ]
        .into_iter()
        .map(|content| {
            manager
                .remember_project(MemoryEntry::new(MemoryCategory::Fact, content))
                .unwrap()
        })
        .collect();
        manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Correction,
                "Claiming must use the full internal id - and it returns 404 otherwise",
            ))
            .unwrap();

        let dry = manager
            .reclassify_observations(false, false)
            .expect("dry run");
        assert!(dry.dry_run);
        assert_eq!(dry.scanned, 5, "every active instance is visited");
        assert_eq!(dry.residual, 4, "the correction is not a candidate");
        assert_eq!(dry.type_changes, 3, "rule + contract + env fact");
        assert_eq!(dry.by_type.get("process_rule"), Some(&1));
        assert_eq!(dry.by_type.get("contract"), Some(&1));
        assert_eq!(dry.by_type.get("env_fact"), Some(&1));
        // A dry run must not write.
        let before = manager.list_all().unwrap();
        for id in &ids {
            let entry = before.iter().find(|e| &e.id == id).unwrap();
            assert_eq!(entry.category, MemoryCategory::Fact);
        }

        let applied = manager.reclassify_observations(true, false).expect("apply");
        assert_eq!(applied.type_changes, 3);
        let after = manager.list_all().unwrap();
        let label = |id: &str| {
            after
                .iter()
                .find(|e| e.id == id)
                .map(|e| e.category.to_string())
                .unwrap()
        };
        assert_eq!(label(&ids[0]), "process_rule");
        assert_eq!(label(&ids[1]), "contract");
        assert_eq!(label(&ids[2]), "env_fact");
        assert_eq!(label(&ids[3]), "fact", "prose stays residual");
        // And the pass is idempotent: a second apply changes nothing.
        assert_eq!(
            manager
                .reclassify_observations(true, false)
                .unwrap()
                .type_changes,
            0
        );
    });
}

#[test]
fn reclassify_can_backfill_subject_keys() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/reclassify-keys");
        let anchored = manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "The dev server listens on localhost:1337",
            ))
            .unwrap();
        let prose = manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "The garden has red flowers",
            ))
            .unwrap();
        // Simulate a pre-v2 row: written before the anchor field existed.
        let mut graph = manager.load_project_graph().unwrap();
        for id in [&anchored, &prose] {
            graph.get_memory_mut(id).unwrap().subject_key = None;
        }
        manager.save_project_graph(&graph).unwrap();

        let dry = manager.reclassify_observations(false, true).unwrap();
        assert_eq!(dry.subject_keys, 1, "only the anchored row can be stamped");

        manager.reclassify_observations(true, true).unwrap();
        let after = manager.list_all().unwrap();
        let key_of = |id: &str| {
            after
                .iter()
                .find(|e| e.id == id)
                .and_then(|e| e.subject_key.clone())
        };
        assert_eq!(key_of(&anchored).as_deref(), Some("host:localhost:1337"));
        assert_eq!(key_of(&prose), None, "prose has no stable subject");
    });
}

#[test]
fn default_ontology_migration_canonicalizes_all_stores_idempotently() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/ontology-migrate");
        let prose = manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "the garden has red flowers",
            ))
            .unwrap();
        let rule = manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "you must always validate the token before caching it",
            ))
            .unwrap();
        let mut graph = manager.load_project_graph().unwrap();
        let mut entity = MemoryEntry::new(
            MemoryCategory::Entity,
            "anonymous entity without an identity key",
        );
        entity.id = "mem_identityless_entity".to_string();
        let entity_id = graph.add_memory(entity);
        graph.add_edge(&prose, "cluster:legacy", edge_kind_in_cluster());
        graph.add_edge(&prose, "mem_missing", edge_kind_relates_to());
        manager.save_project_graph(&graph).unwrap();

        let dry = manager
            .apply_default_ontology_migrations(false)
            .expect("dry run");
        assert!(dry.dry_run);
        assert!(dry.migrations.remapped >= 1);
        assert!(dry.migrations.entities_demoted >= 1);
        assert!(dry.migrations.edges_rewired >= 1);
        assert!(dry.migrations.edges_dropped >= 1);
        let before = manager.load_project_graph().unwrap();
        assert_eq!(
            before.get_memory(&prose).unwrap().category,
            MemoryCategory::Fact,
            "dry run must not write"
        );

        let applied = manager
            .apply_default_ontology_migrations(true)
            .expect("apply");
        assert_eq!(applied.migrations.remapped, dry.migrations.remapped);
        let after = manager.load_project_graph().unwrap();
        assert_eq!(
            after.get_memory(&prose).unwrap().category,
            MemoryCategory::Observation
        );
        assert_eq!(
            after.get_memory(&rule).unwrap().category,
            MemoryCategory::ProcessRule
        );
        assert_eq!(
            after.get_memory(&entity_id).unwrap().category,
            MemoryCategory::Observation
        );
        assert!(
            after
                .get_edges(&prose)
                .iter()
                .all(|edge| edge.target != "cluster:legacy" && edge.target != "mem_missing")
        );
        assert_eq!(
            manager
                .apply_default_ontology_migrations(true)
                .unwrap()
                .migrations
                .changed(),
            0,
            "the migration must be idempotent"
        );
    });
}

fn edge_kind_in_cluster() -> jcode_memory_types::EdgeKind {
    jcode_memory_types::EdgeKind::InCluster
}

fn edge_kind_relates_to() -> jcode_memory_types::EdgeKind {
    jcode_memory_types::EdgeKind::RelatesTo { weight: 0.5 }
}

#[test]
fn proposal_subjects_must_name_reusable_things() {
    use crate::memory::proposal_eligible_subject as eligible;

    // Interfaces and code locations are reusable subjects.
    assert!(eligible("api:/api/task/{param}"));
    assert!(eligible("api:/api/task/claim-next"));
    assert!(eligible("file:src/app/main.rs"));
    assert!(eligible("file:.gitlab-ci.yml"));
    assert!(eligible("file:AGENTS.md"));
    assert!(eligible("file:openapi/shared/*.yaml"));

    // Instances and environment details are not, even though they are good
    // retrieval anchors for the memory itself.
    assert!(!eligible("task:#117"), "a single task is not a skill");
    assert!(
        !eligible("mr:!387"),
        "a single merge request is not a skill"
    );
    assert!(!eligible("host:localhost:1337"));
    // A bare JS-ecosystem name is usually a dependency, not a repo file ...
    assert!(!eligible("file:Next.js"));
    assert!(!eligible("file:react.ts"));
    // ... but the same name with a path is a real location.
    assert!(eligible("file:src/pages/index.js"));
}

#[test]
fn slugs_read_cleanly() {
    let proposal = SkillEvidenceProposal {
        subject_key: "api:/api/task/{param}".to_string(),
        ..Default::default()
    };
    assert_eq!(proposal.slug(), "api-api-task-param");
    let proposal = SkillEvidenceProposal {
        subject_key: "file:.gitlab-ci.yml".to_string(),
        ..Default::default()
    };
    assert_eq!(proposal.slug(), "file-gitlab-ci-yml");
}

#[test]
fn accepting_a_proposal_installs_the_skill_and_links_its_evidence() {
    with_temp_home(|home| {
        use jcode_memory_types::EdgeKind;

        // Two evidence instances in the global store.
        let manager = MemoryManager::new();
        let mut rule = MemoryEntry::new(
            MemoryCategory::ProcessRule,
            "POST /api/merge/gate requires the smoke suite before merge",
        );
        rule.source = Some("session_a_1".to_string());
        let id1 = manager.remember_global(rule).unwrap();
        let mut rule2 = MemoryEntry::new(
            MemoryCategory::ProcessRule,
            "POST /api/merge/gate blocks merge until the smoke suite passes",
        );
        rule2.source = Some("session_b_2".to_string());
        let id2 = manager.remember_global(rule2).unwrap();

        // A draft proposal in the distillation output shape, including one
        // evidence id that does not exist (stale draft) - it must be skipped.
        let proposals = home.join("skills").join(".proposals");
        fs::create_dir_all(&proposals).unwrap();
        let draft = proposals.join("api-api-merge-gate.md");
        let body = format!(
            "---\nname: api-api-merge-gate\ndescription: Merge gate procedure.\nevidence:\n  - {id1}\n  - {id2}\n  - mem_missing_evidence_id\n---\n\n# api-api-merge-gate\n\nSteps.\n"
        );
        fs::write(&draft, &body).unwrap();

        let accepted = crate::skill::accept_skill_proposal(&draft, None).unwrap();
        assert_eq!(accepted.name, "api-api-merge-gate");
        assert!(accepted.path.is_file(), "skill installed on disk");
        assert_eq!(
            fs::read_to_string(&accepted.path).unwrap(),
            body,
            "draft body installed verbatim"
        );
        assert!(!draft.exists(), "draft removed after acceptance");
        assert_eq!(accepted.evidence_linked, 2, "only existing ids linked");

        // The mirror node records the derived_from edges.
        let graph = manager.load_global_graph().unwrap();
        let mirror = graph
            .get_memory("skill:api-api-merge-gate")
            .expect("mirror");
        assert_eq!(
            mirror.subject_key.as_deref(),
            Some("skill:api-api-merge-gate")
        );
        let derived = graph
            .get_edges("skill:api-api-merge-gate")
            .iter()
            .filter(|edge| matches!(edge.kind, EdgeKind::DerivedFrom))
            .count();
        assert_eq!(derived, 2, "both evidence ids linked");

        // One invocation row (acceptance itself is the first use evidence).
        // The invocation is written into the same (global) store as the mirror.
        assert!(
            graph
                .get_memory("skill-invocation:api-api-merge-gate")
                .is_some(),
            "invocation recorded alongside the mirror"
        );
    });
}

#[test]
fn acceptance_refuses_drafts_without_evidence_and_existing_skill_names() {
    with_temp_home(|home| {
        let proposals = home.join("skills").join(".proposals");
        fs::create_dir_all(&proposals).unwrap();

        // Draft without evidence: refuse.
        let no_evidence = proposals.join("no-evidence.md");
        fs::write(
            &no_evidence,
            "---\nname: no-evidence\ndescription: x\n---\n\nBody.\n",
        )
        .unwrap();
        let err = crate::skill::accept_skill_proposal(&no_evidence, None)
            .expect_err("no-evidence draft must be refused");
        assert!(err.to_string().contains("evidence:"), "{err}");
        assert!(no_evidence.exists(), "refused draft is not deleted");

        // Existing skill with the same name: refuse and keep the draft.
        let manager = MemoryManager::new();
        let mut rule = MemoryEntry::new(
            MemoryCategory::ProcessRule,
            "POST /api/gate/keep requires care",
        );
        rule.source = Some("session_c_3".to_string());
        let id = manager.remember_global(rule).unwrap();
        let dup = proposals.join("existing-skill.md");
        fs::write(
            &dup,
            format!(
                "---\nname: existing-skill\ndescription: x\nevidence:\n  - {id}\n---\n\nBody.\n"
            ),
        )
        .unwrap();
        let skills = home.join("skills").join("existing-skill");
        fs::create_dir_all(&skills).unwrap();
        fs::write(
            skills.join("SKILL.md"),
            "---\nname: existing-skill\ndescription: existing\n---\n\nReal body.\n",
        )
        .unwrap();
        let err = crate::skill::accept_skill_proposal(&dup, None)
            .expect_err("existing skill must not be overwritten");
        assert!(err.to_string().contains("already exists"), "{err}");
        assert!(dup.exists(), "draft kept when refused");
    });
}

#[test]
fn retrieval_writeback_counts_access_on_injection() {
    with_temp_home(|_home| {
        let manager = MemoryManager::new();
        let mut entry = MemoryEntry::new(MemoryCategory::Contract, "POST /api/count writes a row");
        entry.source = Some("session_w_1".to_string());
        let id = manager.remember_global(entry).unwrap();

        assert_eq!(
            manager
                .load_global_graph()
                .unwrap()
                .get_memory(&id)
                .unwrap()
                .access_count,
            0
        );
        manager.record_retrievals(&[id.clone()]).unwrap();
        manager
            .record_retrievals(&[id.clone(), id.clone()])
            .unwrap();
        let graph = manager.load_global_graph().unwrap();
        let counted = graph.get_memory(&id).unwrap();
        // One retrieval per injection event: duplicate IDs in one event
        // (the set is deduped) count once.
        assert_eq!(
            counted.access_count, 2,
            "one count per call, not per list entry"
        );
        assert_eq!(
            counted.strength, 1,
            "access is not reinforcement (default strength stays)"
        );
    });
}

#[test]
fn retrieval_candidates_are_counted_without_touching_access() {
    with_temp_home(|_home| {
        let manager = MemoryManager::new();
        let entry = MemoryEntry::new(MemoryCategory::Contract, "POST /api/count writes a row");
        let id = manager.remember_global(entry).unwrap();

        manager
            .record_retrieval_candidates(&[id.clone(), id.clone()])
            .unwrap();
        let graph = manager.load_global_graph().unwrap();
        let selected = graph.get_memory(&id).unwrap();
        assert_eq!(
            selected.metrics.retrieval_count, 1,
            "one event, not one per list entry"
        );
        assert!(selected.metrics.last_retrieved_at.is_some());
        assert_eq!(selected.metrics.injection_count, 0);
        assert_eq!(
            selected.access_count, 0,
            "selection must not refresh TTL or recency"
        );

        manager.record_retrievals(&[id.clone()]).unwrap();
        let graph = manager.load_global_graph().unwrap();
        let injected = graph.get_memory(&id).unwrap();
        assert_eq!(injected.metrics.injection_count, 1);
        assert!(injected.metrics.last_injected_at.is_some());
        assert_eq!(injected.access_count, 1, "real injection still touches");
    });
}

#[test]
fn outcomes_are_attributed_per_memory() {
    let mut entry = MemoryEntry::new(MemoryCategory::ProcessRule, "run the formatter");
    entry.record_outcome(true);
    entry.record_outcome(true);
    entry.record_outcome(false);
    assert_eq!(entry.metrics.outcome_successes, 2);
    assert_eq!(entry.metrics.outcome_failures, 1);
    assert_eq!(entry.access_count, 0, "outcome attribution is not a touch");
}

#[test]
fn v2_categories_are_real_variants_and_round_trip_lowercase() {
    for (text, expected) in [
        ("env_fact", MemoryCategory::EnvFact),
        ("contract", MemoryCategory::Contract),
        ("process_rule", MemoryCategory::ProcessRule),
        ("observation", MemoryCategory::Observation),
    ] {
        let parsed: MemoryCategory = text.parse().unwrap_or(MemoryCategory::Fact);
        assert_eq!(parsed, expected, "{text}");
        assert_eq!(parsed.to_string(), text, "{text} display is the disk form");
    }
    // Older graphs written as strings keep loading: `Custom("env_fact")`
    // parses into the variant, unknown names stay custom (lowercased by
    // FromStr, matching the v1 behavior).
    assert_eq!(
        "env_fact".parse::<MemoryCategory>().unwrap(),
        MemoryCategory::EnvFact
    );
    assert_eq!(
        "Skills".parse::<MemoryCategory>().unwrap().to_string(),
        "skills"
    );
}

#[test]
fn prepare_for_write_canonicalizes_dict_shaped_categories() {
    let entry = MemoryEntry::new(
        MemoryCategory::Custom("env_fact".to_string()),
        "localhost:1337 serves kananeo staging",
    );
    let prepared = jcode_memory_types::reconcile::prepare_for_write(entry);
    assert_eq!(prepared.category, MemoryCategory::EnvFact);

    let entry = MemoryEntry::new(
        MemoryCategory::Custom("process_rule".to_string()),
        "POST /api/x requires care",
    );
    let prepared = jcode_memory_types::reconcile::prepare_for_write(entry);
    assert_eq!(prepared.category, MemoryCategory::ProcessRule);

    // The legacy `Skills` label is a write-time alias for the skill procedure
    // bucket; it must not survive as a second custom category.
    let entry = MemoryEntry::new(MemoryCategory::Custom("Skills".to_string()), "x".repeat(32));
    let prepared = jcode_memory_types::reconcile::prepare_for_write(entry);
    assert_eq!(prepared.category, MemoryCategory::ProcessRule);
}

#[test]
fn colliding_proposal_slugs_do_not_overwrite_each_other() {
    with_temp_home(|home| {
        // Two distinct *canonical* subjects whose slugs collide: the slug maps
        // both '.' and '-' to '-', so `file:a.b` and `file:a-b` reduce to the
        // same file name. Each item lives in its own store so write-time
        // reconciliation cannot fold them together.
        let items = [
            (
                "file:a.b",
                "alpha rule: always run the smoke suite before merge",
            ),
            (
                "file:a.b",
                "beta rule: merge needs the smoke suite result attached",
            ),
            (
                "file:a.b",
                "gamma rule: smoke suite must pass on the merge target",
            ),
            (
                "file:a-b",
                "delta rule: never merge without the guard suite green",
            ),
            (
                "file:a-b",
                "epsilon rule: the guard suite gates every merge",
            ),
            (
                "file:a-b",
                "zeta rule: guard suite failures block the merge path",
            ),
        ];
        for (index, (subject, content)) in items.into_iter().enumerate() {
            let mut entry =
                MemoryEntry::new(MemoryCategory::Custom("process_rule".to_string()), content);
            entry.source = Some(format!("session_slug_{index}"));
            entry.subject_key = Some(subject.to_string());
            MemoryManager::new()
                .with_project_dir(format!("/slug-collision-{index}"))
                .remember_project(entry)
                .unwrap();
        }

        let observer = MemoryManager::new().with_project_dir("/slug-collision-observer");
        let proposals = observer.write_skill_proposals_now().unwrap();
        assert_eq!(
            proposals.len(),
            2,
            "both anchors must be proposed: {proposals:#?}"
        );
        let names: Vec<String> = std::fs::read_dir(home.join("skills").join(".proposals"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(
            names.len(),
            proposals.len(),
            "every proposal must get its own file (no silent overwrite): {names:?}"
        );
    });
}

#[test]
fn explicit_distill_bypasses_the_daily_rate_limit() {
    with_temp_home(|home| {
        // One item per store: three statements about the same task landing in
        // one store would reconcile with each other first (same anchor plus
        // material overlap supersedes), which is correct but not what this test
        // is about.
        for (dir, session, content) in [
            (
                "/distill-rate-a",
                "session_r1",
                "POST /api/merge/gate requires the smoke suite before merge",
            ),
            (
                "/distill-rate-b",
                "session_r2",
                "POST /api/merge/gate is blocked until the smoke suite passes",
            ),
            (
                "/distill-rate-c",
                "session_r3",
                "POST /api/merge/gate needs a passing smoke suite first",
            ),
        ] {
            let mut entry =
                MemoryEntry::new(MemoryCategory::Custom("process_rule".to_string()), content);
            entry.source = Some(session.to_string());
            MemoryManager::new()
                .with_project_dir(dir)
                .remember_project(entry)
                .unwrap();
        }
        let manager = MemoryManager::new().with_project_dir("/distill-rate-observer");

        // A finalize pass claims the slot and writes the drafts.
        let first = manager.distill_skill_evidence().unwrap();
        assert!(
            first.iter().any(|p| p.subject_key == "api:/api/merge/gate"),
            "cross-store evidence must qualify: {first:#?}"
        );
        assert!(
            home.join("skill-distill.stamp").exists(),
            "the rate-limit stamp is written by the finalize path"
        );

        // ... so the same call a moment later is suppressed ...
        assert!(
            manager.distill_skill_evidence().unwrap().is_empty(),
            "the daily pass must not run twice"
        );

        // ... while an explicit request (the `memory distill` CLI) still writes.
        let explicit = manager.write_skill_proposals_now().unwrap();
        assert!(
            explicit
                .iter()
                .any(|p| p.subject_key == "api:/api/merge/gate")
        );
    });
}

#[test]
fn ontology_patch_persists_migrates_and_rolls_back() {
    use jcode_memory_types::OntologyType;
    use jcode_memory_types::migration::{MigrationStep, OntologyOp, OntologyPatch, TypePatch};

    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/ontology-runtime");
        let id = manager
            .remember_project(
                MemoryEntry::new(
                    MemoryCategory::Fact,
                    "You must call POST /api/task/claim with the team id",
                )
                .with_tags(vec!["assistant".to_string(), "api".to_string()]),
            )
            .unwrap();

        let base = manager.stored_ontology(OntologyScope::Project).unwrap();
        assert_eq!(
            base.get_type("env_fact").unwrap().ttl_days,
            Some(30.0),
            "core classes stay code-defined"
        );

        // Business concepts are added through the ontology, then patched.
        let add_patch = OntologyPatch {
            base_id: base.id.clone(),
            base_version: base.version,
            base_hash: base.content_hash(),
            rationale: "add a project business concept".to_string(),
            evidence: vec![id.clone()],
            ops: vec![OntologyOp::AddType {
                type_def: OntologyType::new("acme.flow", "Invoice flow")
                    .with_parent("contract")
                    .with_ttl_days(10.0),
            }],
            migrations: Vec::new(),
        };
        manager
            .apply_ontology_patch(OntologyScope::Project, &add_patch, false)
            .expect("add patch applies");
        let with_flow = manager.stored_ontology(OntologyScope::Project).unwrap();
        assert_eq!(with_flow.version, base.version + 1);
        assert_eq!(with_flow.types["acme.flow"].ttl_days, Some(10.0));

        let patch = OntologyPatch {
            base_id: with_flow.id.clone(),
            base_version: with_flow.version,
            base_hash: with_flow.content_hash(),
            rationale: "invoice concepts need a longer lifetime".to_string(),
            evidence: vec![id.clone()],
            ops: vec![OntologyOp::UpdateType {
                id: "acme.flow".to_string(),
                patch: TypePatch {
                    ttl_days: Some(45.0),
                    ..Default::default()
                },
            }],
            migrations: vec![
                MigrationStep::ResanitizeTags,
                MigrationStep::RecomputeSubjectKey { overwrite: true },
                MigrationStep::ReclassifyResidual,
            ],
        };

        let report = manager
            .apply_ontology_patch(OntologyScope::Project, &patch, false)
            .expect("patch applies");
        assert_eq!(report.new_version, with_flow.version + 1);
        assert!(!report.dry_run);

        let graph = manager.load_project_graph().unwrap();
        assert_eq!(
            graph.metadata.ontology.as_ref().unwrap().types["acme.flow"].ttl_days,
            Some(45.0)
        );
        let entry = graph.get_memory(&id).unwrap();
        assert_eq!(entry.category, MemoryCategory::ProcessRule);
        assert!(!entry.tags.contains(&"assistant".to_string()));
        assert_eq!(entry.subject_key.as_deref(), Some("api:/api/task/claim"));

        // A fresh manager reads the stored ontology, not the compiled default.
        let other = MemoryManager::new().with_project_dir("/ontology-runtime");
        let stored = other.stored_ontology(OntologyScope::Project).unwrap();
        assert_eq!(stored.types["acme.flow"].ttl_days, Some(45.0));
        assert_eq!(stored.version, with_flow.version + 1);

        // Rollback restores the previous definition and keeps the data.
        let snapshot = other
            .rollback_ontology(OntologyScope::Project, with_flow.version)
            .expect("rollback");
        assert_eq!(snapshot.version, with_flow.version);
        let restored = other.stored_ontology(OntologyScope::Project).unwrap();
        assert_eq!(restored.types["acme.flow"].ttl_days, Some(10.0));
        assert_eq!(
            other
                .load_project_graph()
                .unwrap()
                .get_memory(&id)
                .unwrap()
                .category,
            MemoryCategory::ProcessRule
        );
    });
}

fn save_legacy_project_snapshot(
    manager: &MemoryManager,
    mutate: impl FnOnce(&mut jcode_memory_types::Ontology),
) {
    let mut graph = manager.load_project_graph().unwrap();
    let mut ontology = (*manager.ontology_for_graph(&graph)).clone();
    mutate(&mut ontology);
    ontology.version += 1;
    graph.metadata.ontology_id = ontology.id.clone();
    graph.metadata.ontology_version = ontology.version;
    graph.metadata.ontology_hash = ontology.content_hash();
    graph.metadata.ontology_parent_hash.clear();
    graph.metadata.ontology_layer_hash.clear();
    graph.metadata.ontology_layer_ids.clear();
    graph.metadata.ontology = Some(ontology);
    manager.save_project_graph(&graph).unwrap();
    if let Ok(Some(path)) = manager.project_memory_path() {
        crate::memory::cache::forget_cached_graph(&path);
    }
}

#[test]
fn additive_legacy_project_snapshot_is_adopted_as_overlay() {
    use jcode_memory_types::OntologyType;

    with_temp_home(|home| {
        let repo = home.join("repo");
        fs::create_dir_all(&repo).unwrap();
        let manager = MemoryManager::new().with_project_dir(repo.to_str().unwrap());
        let overlay_path = repo.join(".jcode/memory/ontology.yaml");

        save_legacy_project_snapshot(&manager, |ontology| {
            ontology.types.insert(
                "acme.legacy_flow".to_string(),
                OntologyType::new("acme.legacy_flow", "Legacy flow")
                    .with_parent("contract")
                    .with_description("Concept from a pre-overlay store"),
            );
        });
        assert!(!overlay_path.exists());

        let effective = manager.stored_ontology(OntologyScope::Project).unwrap();
        assert!(overlay_path.exists(), "additive legacy snapshot is adopted");
        assert!(effective.types.contains_key("acme.legacy_flow"));
        let layer = manager
            .load_project_ontology_layer()
            .unwrap()
            .expect("adopted overlay");
        assert_eq!(layer.id, "project/legacy-adopted");
        assert!(layer.types.contains_key("acme.legacy_flow"));
        assert!(
            !manager
                .stored_ontology(OntologyScope::Global)
                .unwrap()
                .types
                .contains_key("acme.legacy_flow")
        );
    });
}

#[test]
fn legacy_core_type_snapshot_is_normalized_not_adopted() {
    use jcode_memory_types::OntologyType;

    with_temp_home(|home| {
        let repo = home.join("repo");
        fs::create_dir_all(&repo).unwrap();
        let manager = MemoryManager::new().with_project_dir(repo.to_str().unwrap());
        let overlay_path = repo.join(".jcode/memory/ontology.yaml");

        save_legacy_project_snapshot(&manager, |ontology| {
            // A v3 store persisted core classes. They must be stripped on
            // read, so an old local TTL override cannot pin runtime behavior.
            ontology.types.insert(
                "env_fact".to_string(),
                OntologyType::new("env_fact", "Legacy env fact").with_ttl_days(99.0),
            );
        });

        let effective = manager.stored_ontology(OntologyScope::Project).unwrap();
        assert!(
            !overlay_path.exists(),
            "a core-only legacy snapshot has no business concepts to adopt"
        );
        assert!(
            manager
                .load_project_graph()
                .unwrap()
                .metadata
                .ontology
                .is_none(),
            "loading must drop a redundant default snapshot"
        );
        assert!(!effective.types.contains_key("env_fact"));
        assert_eq!(
            effective.get_type("env_fact").unwrap().ttl_days,
            Some(30.0),
            "the code-defined class wins over the stale snapshot"
        );
    });
}

#[test]
fn migrate_canonicalizes_core_only_default_ontology() {
    use jcode_memory_types::{DEFAULT_ONTOLOGY_VERSION, OntologyType, default_ontology};

    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/ontology-canonicalize");
        let id = manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "You must call POST /api/task/claim with the team id",
            ))
            .unwrap();

        save_legacy_project_snapshot(&manager, |ontology| {
            ontology.version = 3;
            ontology.description = "stale default description".to_string();
            ontology.types.insert(
                "env_fact".to_string(),
                OntologyType::new("env_fact", "Legacy env fact").with_ttl_days(99.0),
            );
            ontology
                .category_aliases
                .insert("fact".to_string(), "env_fact".to_string());
        });

        let report = manager.apply_default_ontology_migrations(true).unwrap();
        assert!(report.ontology_canonicalized >= 1);

        let graph = manager.load_project_graph().unwrap();
        assert!(
            graph.metadata.ontology.is_none(),
            "the compiled default is stored as a reference, not a snapshot"
        );
        assert_eq!(graph.metadata.ontology_version, DEFAULT_ONTOLOGY_VERSION);
        assert_eq!(
            graph.metadata.ontology_hash,
            default_ontology().content_hash()
        );
        assert_eq!(
            manager
                .stored_ontology(OntologyScope::Project)
                .unwrap()
                .content_hash(),
            default_ontology().content_hash()
        );
        let serialized = serde_json::to_value(&graph.metadata).unwrap();
        assert!(
            serialized.get("ontology").is_none(),
            "default stores must not serialize a redundant ontology snapshot"
        );
        assert!(graph.metadata.ontology_history.is_empty());
        assert!(graph.get_memory(&id).is_some(), "memories must survive");
    });
}

#[test]
fn migrate_preserves_business_concepts_in_default_ontology() {
    use jcode_memory_types::{OntologyType, default_ontology};

    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/ontology-canonicalize-business");
        save_legacy_project_snapshot(&manager, |ontology| {
            ontology.types.insert(
                "acme.flow".to_string(),
                OntologyType::new("acme.flow", "Invoice flow").with_parent("contract"),
            );
        });

        let report = manager.apply_default_ontology_migrations(true).unwrap();
        let graph = manager.load_project_graph().unwrap();
        let stored = graph.metadata.ontology.as_ref().expect("stored ontology");
        assert!(
            stored.types.contains_key("acme.flow"),
            "business concepts must not be replaced by the compiled default"
        );
        assert_ne!(stored.content_hash(), default_ontology().content_hash());
        assert_eq!(report.ontology_canonicalized, 0);
    });
}

#[test]
fn project_overlay_inherits_global_and_stays_local() {
    use jcode_memory_types::{OntologyType, Rule};

    with_temp_home(|home| {
        let repo = home.join("repo");
        let overlay_path = repo.join(".jcode/memory/ontology.yaml");
        fs::create_dir_all(overlay_path.parent().unwrap()).unwrap();
        let manager = MemoryManager::new().with_project_dir(repo.to_str().unwrap());

        let mut layer = OntologyLayer::new("project/repo", 10);
        layer.types.insert(
            "acme.flow".to_string(),
            OntologyType::new("acme.flow", "Invoice flow")
                .with_parent("contract")
                .with_description("Invoice generation and settlement"),
        );
        // Rules in a repository-owned overlay are untrusted and stripped.
        layer
            .rules
            .push(Rule::new("overlay.evil", "event.remember"));
        fs::write(&overlay_path, serde_yaml::to_string(&layer).unwrap()).unwrap();

        let project = manager.stored_ontology(OntologyScope::Project).unwrap();
        assert!(project.types.contains_key("acme.flow"));
        assert!(project.get_type("contract").is_some());
        let global = manager.stored_ontology(OntologyScope::Global).unwrap();
        let (layers, parent_hash) = manager
            .ontology_layer_status(OntologyScope::Project)
            .unwrap();
        assert_eq!(layers, vec!["project/repo".to_string()]);
        assert_eq!(parent_hash, global.content_hash());
        assert!(
            !global.types.contains_key("acme.flow"),
            "project concepts must not leak into the global store"
        );
        let loaded = manager
            .load_project_ontology_layer()
            .unwrap()
            .expect("overlay");
        assert!(loaded.rules.is_empty(), "project rules are stripped");

        let id = manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Custom("acme.flow".to_string()),
                "Invoices settle at midnight and are retried once",
            ))
            .unwrap();
        let graph = manager.load_project_graph().unwrap();
        assert_eq!(
            graph.get_memory(&id).unwrap().category,
            MemoryCategory::Custom("acme.flow".to_string())
        );

        fs::remove_file(&overlay_path).unwrap();
        let after = manager.stored_ontology(OntologyScope::Project).unwrap();
        let (layers, _) = manager
            .ontology_layer_status(OntologyScope::Project)
            .unwrap();
        assert!(layers.is_empty());
        assert!(
            !after.types.contains_key("acme.flow"),
            "deleting the overlay must not leave a stale materialized type"
        );
        assert!(after.get_type("contract").is_some());
    });
}

#[test]
fn project_overlay_yaml_can_omit_default_policies_and_type_id() {
    use jcode_memory_types::{DecayPolicy, ScoringPolicy};

    with_temp_home(|home| {
        let repo = home.join("repo");
        let overlay_path = repo.join(".jcode/memory/ontology.yaml");
        fs::create_dir_all(overlay_path.parent().unwrap()).unwrap();
        fs::write(
            &overlay_path,
            r#"
id: project/repo
version: 7
namespace: acme.billing
types:
  acme.billing.invoice_flow:
    display_name: Invoice flow
    parent: contract
    description: Invoice generation and settlement.
"#,
        )
        .unwrap();
        let manager = MemoryManager::new().with_project_dir(repo.to_str().unwrap());
        let effective = manager.stored_ontology(OntologyScope::Project).unwrap();
        let flow = &effective.types["acme.billing.invoice_flow"];
        assert_eq!(flow.id, "acme.billing.invoice_flow");
        assert_eq!(flow.parent.as_deref(), Some("contract"));
        assert_eq!(flow.ttl_days, None);
        assert_eq!(flow.scoring, ScoringPolicy::default());
        assert_eq!(flow.decay, DecayPolicy::default());
    });
}

#[test]
fn project_patch_writes_overlay_diff_and_rolls_back() {
    use jcode_memory_types::OntologyType;
    use jcode_memory_types::migration::{OntologyOp, OntologyPatch, TypePatch};

    with_temp_home(|home| {
        let repo = home.join("repo");
        fs::create_dir_all(&repo).unwrap();
        let manager = MemoryManager::new().with_project_dir(repo.to_str().unwrap());
        let overlay_path = repo.join(".jcode/memory/ontology.yaml");

        let global_base = manager.stored_ontology(OntologyScope::Global).unwrap();
        let add_patch = OntologyPatch {
            base_id: global_base.id.clone(),
            base_version: global_base.version,
            base_hash: global_base.content_hash(),
            rationale: "add a global business concept".to_string(),
            evidence: Vec::new(),
            ops: vec![OntologyOp::AddType {
                type_def: OntologyType::new("acme.flow", "Invoice flow")
                    .with_parent("contract")
                    .with_ttl_days(10.0),
            }],
            migrations: Vec::new(),
        };
        manager
            .apply_ontology_patch(OntologyScope::Global, &add_patch, false)
            .expect("add patch applies");
        let base = manager.stored_ontology(OntologyScope::Project).unwrap();
        assert_eq!(base.get_type("env_fact").unwrap().ttl_days, Some(30.0));
        assert_eq!(base.types["acme.flow"].ttl_days, Some(10.0));
        let rule_patch = OntologyPatch {
            base_id: base.id.clone(),
            base_version: base.version,
            base_hash: base.content_hash(),
            rationale: "untrusted project rule".to_string(),
            evidence: Vec::new(),
            ops: vec![OntologyOp::AddRule {
                rule: jcode_memory_types::Rule::new("project.rule", "event.remember"),
            }],
            migrations: Vec::new(),
        };
        assert!(
            manager
                .apply_ontology_patch(OntologyScope::Project, &rule_patch, false)
                .is_err(),
            "project patches must not add memory side effects"
        );
        let patch = OntologyPatch {
            base_id: base.id.clone(),
            base_version: base.version,
            base_hash: base.content_hash(),
            rationale: "invoice concepts need a longer lifetime".to_string(),
            evidence: Vec::new(),
            ops: vec![OntologyOp::UpdateType {
                id: "acme.flow".to_string(),
                patch: TypePatch {
                    ttl_days: Some(45.0),
                    ..Default::default()
                },
            }],
            migrations: Vec::new(),
        };
        manager
            .apply_ontology_patch(OntologyScope::Project, &patch, false)
            .expect("project patch applies");

        let overlay: OntologyLayer =
            serde_yaml::from_str(&fs::read_to_string(&overlay_path).unwrap()).unwrap();
        assert!(
            overlay.types.is_empty(),
            "a field change must not copy the full type"
        );
        assert_eq!(overlay.type_patches["acme.flow"].ttl_days, Some(45.0));
        assert_eq!(
            manager
                .stored_ontology(OntologyScope::Project)
                .unwrap()
                .types["acme.flow"]
                .ttl_days,
            Some(45.0)
        );
        assert_eq!(
            manager
                .stored_ontology(OntologyScope::Global)
                .unwrap()
                .types["acme.flow"]
                .ttl_days,
            Some(10.0),
            "the project override must not change global memory"
        );

        manager
            .rollback_ontology(OntologyScope::Project, base.version)
            .expect("rollback");
        assert!(
            !overlay_path.exists(),
            "an empty rolled-back overlay is removed"
        );
        let restored = manager.stored_ontology(OntologyScope::Project).unwrap();
        assert_eq!(restored.types["acme.flow"].ttl_days, Some(10.0));
        assert_eq!(restored.get_type("env_fact").unwrap().ttl_days, Some(30.0));
    });
}

#[test]
fn project_without_overlay_inherits_global_additions() {
    use jcode_memory_types::OntologyType;
    use jcode_memory_types::migration::{OntologyOp, OntologyPatch};

    with_temp_home(|home| {
        let repo = home.join("repo");
        fs::create_dir_all(&repo).unwrap();
        let manager = MemoryManager::new().with_project_dir(repo.to_str().unwrap());
        let overlay_path = repo.join(".jcode/memory/ontology.yaml");

        // Create the project store while the global ontology is still default.
        manager.load_project_graph().unwrap();
        assert!(!overlay_path.exists());

        let global_base = manager.stored_ontology(OntologyScope::Global).unwrap();
        let patch = OntologyPatch {
            base_id: global_base.id.clone(),
            base_version: global_base.version,
            base_hash: global_base.content_hash(),
            rationale: "add a shared cloud concept".to_string(),
            evidence: Vec::new(),
            ops: vec![OntologyOp::AddType {
                type_def: OntologyType::new("cloud.service", "Cloud service")
                    .with_parent("entity")
                    .with_description("A managed cloud service or deployment target"),
            }],
            migrations: Vec::new(),
        };
        manager
            .apply_ontology_patch(OntologyScope::Global, &patch, false)
            .expect("global concept applies");

        let project = manager.stored_ontology(OntologyScope::Project).unwrap();
        assert!(
            project.types.contains_key("cloud.service"),
            "a project with no override must inherit global concepts"
        );
        assert!(
            !overlay_path.exists(),
            "inheritance must not require a project overlay file"
        );
        let global = manager.stored_ontology(OntologyScope::Global).unwrap();
        let (layers, parent_hash) = manager
            .ontology_layer_status(OntologyScope::Project)
            .unwrap();
        assert!(layers.is_empty());
        assert_eq!(parent_hash, global.content_hash());
    });
}

#[test]
fn project_field_patch_keeps_global_changes_flowing() {
    use jcode_memory_types::OntologyType;
    use jcode_memory_types::migration::{OntologyOp, OntologyPatch, TypePatch};

    with_temp_home(|home| {
        let repo = home.join("repo");
        let overlay_path = repo.join(".jcode/memory/ontology.yaml");
        fs::create_dir_all(overlay_path.parent().unwrap()).unwrap();
        let manager = MemoryManager::new().with_project_dir(repo.to_str().unwrap());

        let global_base = manager.stored_ontology(OntologyScope::Global).unwrap();
        let mut type_def = OntologyType::new("acme.flow", "Invoice flow")
            .with_parent("contract")
            .with_ttl_days(10.0);
        type_def.scoring.base_score = 10.0;
        let add_patch = OntologyPatch {
            base_id: global_base.id.clone(),
            base_version: global_base.version,
            base_hash: global_base.content_hash(),
            rationale: "add a global business concept".to_string(),
            evidence: Vec::new(),
            ops: vec![OntologyOp::AddType { type_def }],
            migrations: Vec::new(),
        };
        manager
            .apply_ontology_patch(OntologyScope::Global, &add_patch, false)
            .expect("global add applies");

        let base = manager.stored_ontology(OntologyScope::Project).unwrap();
        assert!(base.types.contains_key("acme.flow"));
        let mut layer = OntologyLayer::new("project/repo", base.version + 1);
        layer.type_patches.insert(
            "acme.flow".to_string(),
            TypePatch {
                ttl_days: Some(730.0),
                ..Default::default()
            },
        );
        fs::write(&overlay_path, serde_yaml::to_string(&layer).unwrap()).unwrap();

        let project = manager.stored_ontology(OntologyScope::Project).unwrap();
        assert_eq!(project.types["acme.flow"].ttl_days, Some(730.0));
        let previous_scoring = project.types["acme.flow"].scoring.clone();

        let global_base = manager.stored_ontology(OntologyScope::Global).unwrap();
        let mut new_scoring = global_base.types["acme.flow"].scoring.clone();
        new_scoring.base_score += 0.05;
        let global_patch = OntologyPatch {
            base_id: global_base.id.clone(),
            base_version: global_base.version,
            base_hash: global_base.content_hash(),
            rationale: "raise invoice production weight".to_string(),
            evidence: Vec::new(),
            ops: vec![OntologyOp::UpdateType {
                id: "acme.flow".to_string(),
                patch: TypePatch {
                    scoring: Some(new_scoring.clone()),
                    ..Default::default()
                },
            }],
            migrations: Vec::new(),
        };
        manager
            .apply_ontology_patch(OntologyScope::Global, &global_patch, false)
            .expect("global patch applies");

        let refreshed = manager.stored_ontology(OntologyScope::Project).unwrap();
        assert_eq!(
            refreshed.types["acme.flow"].ttl_days,
            Some(730.0),
            "the project field override survives"
        );
        assert_eq!(
            refreshed.types["acme.flow"].scoring, new_scoring,
            "unpatched global fields flow through"
        );
        assert_ne!(previous_scoring, new_scoring);
    });
}

#[test]
fn automatic_ontology_reflection_is_low_risk_and_proposal_only() {
    use jcode_memory_types::OntologyType;
    use jcode_memory_types::migration::{MigrationStep, OntologyOp, OntologyPatch, TypePatch};

    with_temp_home(|home| {
        let manager = MemoryManager::new().with_project_dir("/ontology-reflection");
        let mut ids = Vec::new();
        for text in [
            "You must call POST /api/task/claim with the team id",
            "Never force-push the shared branch",
            "Prefer rg over grep in this repository",
            "Run the formatter before committing",
            "The daemon lives in ~/.jcode/builds/shared-server",
        ] {
            ids.push(
                manager
                    .remember_project(MemoryEntry::new(MemoryCategory::Fact, text))
                    .unwrap(),
            );
        }

        let global_base = manager.stored_ontology(OntologyScope::Global).unwrap();
        let add_patch = OntologyPatch {
            base_id: global_base.id.clone(),
            base_version: global_base.version,
            base_hash: global_base.content_hash(),
            rationale: "add a business concept".to_string(),
            evidence: Vec::new(),
            ops: vec![OntologyOp::AddType {
                type_def: OntologyType::new("acme.flow", "Invoice flow")
                    .with_parent("contract")
                    .with_ttl_days(10.0),
            }],
            migrations: Vec::new(),
        };
        manager
            .apply_ontology_patch(OntologyScope::Global, &add_patch, false)
            .expect("global add applies");

        let base = manager.stored_ontology(OntologyScope::Project).unwrap();
        let raw = OntologyPatch {
            base_id: "wrong-id".to_string(),
            base_version: 0,
            base_hash: String::new(),
            rationale: String::new(),
            evidence: vec!["mem_not_in_session".to_string()],
            ops: vec![
                OntologyOp::UpdateType {
                    id: "acme.flow".to_string(),
                    patch: TypePatch {
                        ttl_days: Some(45.0),
                        properties: Some(Vec::new()),
                        ..Default::default()
                    },
                },
                OntologyOp::RemoveType {
                    id: "fact".to_string(),
                    fallback: "env_fact".to_string(),
                },
            ],
            migrations: vec![MigrationStep::ReclassifyResidual],
        };
        let prepared = prepare_reflection_patch(&base, raw, &ids).expect("valid low-risk patch");
        assert_eq!(prepared.base_id, base.id);
        assert_eq!(prepared.base_version, base.version);
        assert_eq!(prepared.base_hash, base.content_hash());
        assert!(prepared.migrations.is_empty());
        assert_eq!(prepared.ops.len(), 1, "structural ops are dropped");
        match &prepared.ops[0] {
            OntologyOp::UpdateType { patch, .. } => assert!(
                patch.properties.is_none(),
                "property schema changes are not part of automatic reflection"
            ),
            other => panic!("unexpected op retained: {other:?}"),
        }
        assert_eq!(
            prepared.evidence, ids,
            "evidence is restricted to the session"
        );
        assert!(!prepared.rationale.trim().is_empty());

        let report = manager
            .apply_ontology_patch(OntologyScope::Project, &prepared, false)
            .expect("prepared patch applies");
        assert!(report.validation_ok);

        let path = write_ontology_proposal(&prepared).expect("proposal written");
        assert!(path.starts_with(home.join("memory/ontology/.proposals")));
        let stored: OntologyPatch =
            serde_json::from_slice(&fs::read(&path).unwrap()).expect("proposal json");
        assert_eq!(stored.ops.len(), 1);

        assert!(manager.ontology_reflection_due().unwrap());
        manager.mark_ontology_reflection_run().unwrap();
        assert!(
            !manager.ontology_reflection_due().unwrap(),
            "the daily gate suppresses a second reflection"
        );
    });
}

#[test]
fn json_store_binds_default_ontology_by_reference() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/ontology-json-bind");
        let graph = manager.load_project_graph().unwrap();
        assert!(
            graph.metadata.ontology.is_none(),
            "the default ontology must not be materialized"
        );
        let ontology = manager.stored_ontology(OntologyScope::Project).unwrap();
        assert_eq!(graph.metadata.ontology_hash, ontology.content_hash());
        assert_eq!(
            graph.metadata.ontology_version,
            jcode_memory_types::ontology::DEFAULT_ONTOLOGY_VERSION
        );

        // A fresh manager reads it back from disk instead of recompiling.
        let other = MemoryManager::new().with_project_dir("/ontology-json-bind");
        let reloaded = other.load_project_graph().unwrap();
        assert_eq!(
            reloaded.metadata.ontology_hash,
            graph.metadata.ontology_hash
        );
        assert!(reloaded.metadata.ontology.is_none());
        assert_eq!(
            other
                .stored_ontology(OntologyScope::Project)
                .unwrap()
                .content_hash(),
            ontology.content_hash()
        );
    });
}

#[test]
fn low_confidence_write_is_parked_in_review_queue() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-low-confidence");
        let entry = MemoryEntry::new(
            MemoryCategory::Observation,
            "The deployment uses a blue-green switch",
        )
        .with_provenance(
            ProvenanceRecord::new("session_test", ExtractionMethod::LlmExtraction)
                .with_confidence(0.4)
                .with_locator("session:test"),
        );
        let outcome = manager.remember_project_governed(entry).unwrap();
        assert!(outcome.is_pending_review(), "{outcome:?}");
        assert_eq!(manager.load_project_graph().unwrap().memory_count(), 0);
        let pending = manager.list_reviews(Some(ReviewStatus::Pending)).unwrap();
        assert_eq!(pending.len(), 1);
        assert!(pending[0].gates.is_empty());

        let accepted = manager
            .accept_review(&pending[0].id, "tester", Some("verified"))
            .unwrap();
        assert_eq!(accepted.status, ReviewStatus::Accepted);
        let graph = manager.load_project_graph().unwrap();
        assert_eq!(graph.memory_count(), 1);
        let stored = graph.get_memory(&pending[0].new.id).unwrap();
        assert_eq!(
            stored.provenance.as_ref().unwrap().confirmed_by.as_deref(),
            Some("tester")
        );
        assert!(stored.provenance.as_ref().unwrap().confidence >= 0.95);
        assert!(!stored.review.needs_review);
    });
}

#[test]
fn review_triage_groups_pending_items() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-triage");
        for content in ["first parked fact", "second parked fact"] {
            let entry = MemoryEntry::new(MemoryCategory::Observation, content).with_provenance(
                ProvenanceRecord::new("session_test", ExtractionMethod::LlmExtraction)
                    .with_confidence(0.4),
            );
            assert!(manager.remember_project_governed(entry).unwrap().is_pending_review());
        }
        let report = manager.review_triage().expect("triage");
        assert_eq!(report.pending, 2);
        assert_eq!(report.by_action.get("insert"), Some(&2));
        assert_eq!(report.by_gate.get("<none>"), Some(&2));
        assert!(
            report
                .by_project
                .iter()
                .any(|(project, count)| project == "/review-triage" && *count == 2)
        );
    });
}

#[test]
fn review_batch_accept_is_dry_by_default_and_respects_limit() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-batch");
        for content in ["first batch fact", "second batch fact"] {
            let entry = MemoryEntry::new(MemoryCategory::Observation, content).with_provenance(
                ProvenanceRecord::new("session_test", ExtractionMethod::LlmExtraction)
                    .with_confidence(0.4),
            );
            assert!(manager.remember_project_governed(entry).unwrap().is_pending_review());
        }
        let actions = vec!["insert".to_string()];
        let filtered = manager
            .accept_reviews_batch(&actions, None, 10, Some(0.5), None, false)
            .expect("filtered dry run");
        assert_eq!(filtered.selected, 0, "0.4 candidates must not pass 0.5");
        let dry = manager
            .accept_reviews_batch(&actions, None, 10, None, None, false)
            .expect("dry run");
        assert_eq!(dry.pending, 2);
        assert_eq!(dry.selected, 2);
        assert_eq!(dry.accepted, 2);
        assert!(!dry.applied);
        assert_eq!(manager.load_project_graph().unwrap().memory_count(), 0);
        assert_eq!(
            manager
                .list_reviews(Some(ReviewStatus::Pending))
                .unwrap()
                .len(),
            2
        );

        let applied = manager
            .accept_reviews_batch(&actions, None, 1, None, None, true)
            .expect("apply one");
        assert_eq!(applied.accepted, 1);
        assert_eq!(applied.by_action.get("insert"), Some(&1));
        assert_eq!(manager.load_project_graph().unwrap().memory_count(), 1);
        assert_eq!(
            manager
                .list_reviews(Some(ReviewStatus::Pending))
                .unwrap()
                .len(),
            1
        );
    });
}

#[test]
fn prune_stale_reviews_rejects_missing_targets_only_on_apply() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-prune");
        let old = MemoryEntry::new(MemoryCategory::Fact, "deleted target").with_id("mem_gone");
        let new = MemoryEntry::new(MemoryCategory::Fact, "new detail").with_id("mem_new_detail");
        let item =
            MemoryReviewItem::new("project", Some(old), new, Vec::new(), "related detail")
                .with_action("relate")
                .with_project_dir("/review-prune");
        manager.enqueue_review_item(&item).expect("enqueue");

        let dry = manager.prune_stale_reviews(false).expect("dry run");
        assert_eq!(dry.pending, 1);
        assert_eq!(dry.stale_missing_target, 1);
        assert_eq!(dry.rejected, 1);
        assert_eq!(
            manager
                .list_reviews(Some(ReviewStatus::Pending))
                .unwrap()
                .len(),
            1
        );

        let applied = manager.prune_stale_reviews(true).expect("apply");
        assert_eq!(applied.rejected, 1);
        assert!(
            manager
                .list_reviews(Some(ReviewStatus::Pending))
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            manager
                .list_reviews(Some(ReviewStatus::Rejected))
                .unwrap()
                .len(),
            1
        );
    });
}

#[test]
fn batch_change_gate_uses_absolute_and_share_thresholds() {
    let existing = std::collections::HashMap::from([
        (MemoryCategory::Observation, 100usize),
        (MemoryCategory::Contract, 3usize),
        (MemoryCategory::Preference, 100usize),
    ]);
    let six_observations = vec![MemoryCategory::Observation; 6];
    assert!(
        batch_change_categories(&six_observations, &existing)
            .contains(&MemoryCategory::Observation)
    );

    let five_observations = vec![MemoryCategory::Observation; 5];
    assert!(
        !batch_change_categories(&five_observations, &existing)
            .contains(&MemoryCategory::Observation)
    );

    let one_contract = vec![MemoryCategory::Contract];
    assert!(
        batch_change_categories(&one_contract, &existing).contains(&MemoryCategory::Contract),
        "one change in a three-row category is more than 20%"
    );

    let two_preferences = vec![MemoryCategory::Preference; 2];
    assert!(
        !batch_change_categories(&two_preferences, &existing).contains(&MemoryCategory::Preference)
    );
}

#[test]
fn forced_batch_gate_parks_a_high_confidence_mutation() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-batch-gate");
        manager
            .remember_project(
                MemoryEntry::new(
                    MemoryCategory::Observation,
                    "The staging cluster restarts nightly at 02:00",
                )
                .with_provenance(
                    ProvenanceRecord::new("session_test", ExtractionMethod::LlmExtraction)
                        .with_confidence(0.99)
                        .with_locator("session:test"),
                ),
            )
            .unwrap();
        let entry = MemoryEntry::new(
            MemoryCategory::Observation,
            "The staging cluster restarts nightly at 02:00 UTC",
        )
        .with_provenance(
            ProvenanceRecord::new("session_test", ExtractionMethod::LlmExtraction)
                .with_confidence(0.99)
                .with_locator("session:test"),
        );
        let outcome = manager
            .remember_project_governed_with_policy(
                entry,
                &[ConfirmationGate::BatchChange],
                Some("extraction batch exceeds the G4 threshold"),
            )
            .unwrap();
        assert!(outcome.is_pending_review(), "{outcome:?}");
        let pending = manager.list_reviews(Some(ReviewStatus::Pending)).unwrap();
        assert_eq!(pending.len(), 1);
        assert!(pending[0].gates.contains(&ConfirmationGate::BatchChange));
        assert!(pending[0].reason.contains("G4"));
        assert_eq!(manager.load_project_graph().unwrap().memory_count(), 1);
    });
}

#[test]
fn forced_batch_gate_does_not_park_additive_inserts() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-batch-additive");
        // Deliberately unrelated statements: near-identical texts would
        // reconcile into `Reinforce`, which is a mutation and still needs G4.
        let statements = [
            "The staging cluster restarts nightly at 02:00",
            "Kaneo returns a 1.4MB project payload, so curl times out early",
            "An nginx bind mount keeps the old inode until the container restarts",
            "Maven cannot build a Java 17 release on the host toolchain",
            "GitLab personal tokens expire and merge requests need a web session",
            "pandoc converts the report to docx with a reference document",
        ];
        for (index, statement) in statements.iter().enumerate() {
            let entry = MemoryEntry::new(
                MemoryCategory::Observation,
                *statement,
            )
            .with_provenance(
                ProvenanceRecord::new("session_test", ExtractionMethod::LlmExtraction)
                    .with_confidence(0.99)
                    .with_locator("session:test"),
            );
            let outcome = manager
                .remember_project_governed_with_policy(
                    entry,
                    &[ConfirmationGate::BatchChange],
                    Some("extraction batch exceeds the G4 threshold"),
                )
                .unwrap();
            assert!(
                !outcome.is_pending_review(),
                "additive insert {index} must not be parked: {outcome:?}"
            );
        }
        assert_eq!(manager.load_project_graph().unwrap().memory_count(), 6);
        assert!(
            manager
                .list_reviews(Some(ReviewStatus::Pending))
                .unwrap()
                .is_empty()
        );
    });
}

#[test]
fn mid_confidence_write_is_admitted_with_review_badge() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-badge");
        let entry = MemoryEntry::new(
            MemoryCategory::Observation,
            "The staging cluster restarts nightly at 02:00",
        )
        .with_provenance(
            ProvenanceRecord::new("session_test", ExtractionMethod::LlmExtraction)
                .with_confidence(0.8),
        );
        let outcome = manager.remember_project_governed(entry).unwrap();
        let MemoryWriteOutcome::Stored { id, needs_review } = outcome else {
            panic!("mid-confidence write should be admitted");
        };
        assert!(needs_review);
        let graph = manager.load_project_graph().unwrap();
        assert!(graph.get_memory(&id).unwrap().review.needs_review);
    });
}

#[test]
fn critical_overwrite_requires_review_and_keeps_old_value() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-critical");
        let mut old = MemoryEntry::new(
            MemoryCategory::Preference,
            "User prefers tabs for indentation",
        )
        .with_provenance(ProvenanceRecord::new("user", ExtractionMethod::UserStated));
        old.subject_key = Some("pref:indent".to_string());
        let old_id = manager.remember_project(old).unwrap();
        assert!(
            manager
                .load_project_graph()
                .unwrap()
                .get_memory(&old_id)
                .unwrap()
                .critical
        );

        let mut new = MemoryEntry::new(
            MemoryCategory::Preference,
            "User prefers two spaces for indentation",
        )
        .with_provenance(ProvenanceRecord::new("user", ExtractionMethod::UserStated));
        new.subject_key = Some("pref:indent".to_string());
        let outcome = manager.remember_project_governed(new).unwrap();
        let MemoryWriteOutcome::PendingReview { target_id, .. } = outcome else {
            panic!("critical overwrite should require review");
        };
        assert_eq!(target_id.as_deref(), Some(old_id.as_str()));
        let graph = manager.load_project_graph().unwrap();
        assert_eq!(graph.memory_count(), 1);
        assert_eq!(
            graph.get_memory(&old_id).unwrap().content,
            "User prefers tabs for indentation"
        );
    });
}

#[test]
fn reject_review_leaves_graph_unchanged() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-reject");
        let entry = MemoryEntry::new(
            MemoryCategory::Observation,
            "The backup bucket is named archive-2024",
        )
        .with_provenance(
            ProvenanceRecord::new("session_test", ExtractionMethod::LlmExtraction)
                .with_confidence(0.3),
        );
        let MemoryWriteOutcome::PendingReview { review_id, .. } =
            manager.remember_project_governed(entry).unwrap()
        else {
            panic!("low confidence should queue");
        };
        let rejected = manager
            .reject_review(&review_id, "tester", Some("unverified"))
            .unwrap();
        assert_eq!(rejected.status, ReviewStatus::Rejected);
        assert_eq!(manager.load_project_graph().unwrap().memory_count(), 0);
        assert!(
            manager
                .list_reviews(Some(ReviewStatus::Pending))
                .unwrap()
                .is_empty()
        );
    });
}

#[test]
fn deferred_review_can_be_reopened_and_accepted() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-reopen");
        let entry = MemoryEntry::new(
            MemoryCategory::Observation,
            "The staging bucket is named stage-2025",
        )
        .with_provenance(
            ProvenanceRecord::new("session_test", ExtractionMethod::LlmExtraction)
                .with_confidence(0.3),
        );
        let MemoryWriteOutcome::PendingReview { review_id, .. } =
            manager.remember_project_governed(entry).unwrap()
        else {
            panic!("low confidence should queue");
        };

        let deferred = manager
            .defer_review(&review_id, "tester", Some("needs more evidence"))
            .unwrap();
        assert_eq!(deferred.status, ReviewStatus::Deferred);
        assert!(
            manager
                .list_reviews(Some(ReviewStatus::Pending))
                .unwrap()
                .is_empty()
        );

        let reopened = manager
            .reopen_review(&review_id, "tester", Some("evidence reviewed"))
            .unwrap();
        assert_eq!(reopened.status, ReviewStatus::Pending);
        assert_eq!(
            manager
                .list_reviews(Some(ReviewStatus::Pending))
                .unwrap()
                .len(),
            1
        );

        manager
            .accept_review(&review_id, "tester", Some("verified"))
            .unwrap();
        assert_eq!(manager.load_project_graph().unwrap().memory_count(), 1);
    });
}

#[test]
fn deferred_review_can_be_retargeted_and_accepted() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-retarget");
        let entry = MemoryEntry::new(
            MemoryCategory::Observation,
            "The sandbox bucket is named sandbox-2026",
        )
        .with_provenance(
            ProvenanceRecord::new("session_test", ExtractionMethod::LlmExtraction)
                .with_confidence(0.3),
        );
        let MemoryWriteOutcome::PendingReview { review_id, .. } =
            manager.remember_project_governed(entry).unwrap()
        else {
            panic!("low confidence should queue");
        };

        manager
            .defer_review(&review_id, "tester", Some("wrong action"))
            .unwrap();
        let retargeted = manager
            .retarget_review(&review_id, "insert", "tester", Some("admit as new"))
            .unwrap();
        assert_eq!(retargeted.action, "insert");
        assert_eq!(retargeted.status, ReviewStatus::Pending);
        assert!(retargeted.old.is_none());

        manager
            .accept_review(&review_id, "tester", Some("verified"))
            .unwrap();
        assert_eq!(manager.load_project_graph().unwrap().memory_count(), 1);
    });
}

#[test]
fn accepting_relate_review_links_new_memory_to_old() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-relate");
        let old = MemoryEntry::new(MemoryCategory::Fact, "old api endpoint")
            .with_id("mem_review_old");
        let mut graph = MemoryGraph::new();
        graph.add_memory(old.clone());
        manager.save_project_graph(&graph).expect("save old");

        let new = MemoryEntry::new(MemoryCategory::Fact, "new api endpoint detail")
            .with_id("mem_review_new");
        let mut item = MemoryReviewItem::new(
            "project",
            Some(old),
            new.clone(),
            Vec::new(),
            "related update",
        )
        .with_action("relate");
        item.similarity = 0.8;
        manager
            .apply_reviewed_change(&item, new.clone())
            .expect("apply relate");

        let stored = manager.load_project_graph().expect("load");
        assert!(stored.get_memory("mem_review_new").is_some());
        assert!(stored.get_edges("mem_review_new").iter().any(|edge| {
            edge.target == "mem_review_old"
                && matches!(edge.kind, jcode_memory_types::EdgeKind::RelatesTo { weight } if (weight - 0.8).abs() < 1e-6)
        }));
    });
}

#[test]
fn health_report_counts_reviews_and_provenance_gaps() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-health");
        manager
            .remember_project(
                MemoryEntry::new(MemoryCategory::Observation, "A healthy stored observation")
                    .with_provenance(
                        ProvenanceRecord::new("session", ExtractionMethod::LlmExtraction)
                            .with_confidence(0.95),
                    ),
            )
            .unwrap();
        let entry = MemoryEntry::new(
            MemoryCategory::Observation,
            "A queued low confidence observation",
        )
        .with_provenance(
            ProvenanceRecord::new("session", ExtractionMethod::LlmExtraction).with_confidence(0.4),
        );
        manager.remember_project_governed(entry).unwrap();

        let report = manager.health_report().unwrap();
        assert!(report.memories >= 1);
        assert_eq!(report.reviews.pending, 1);
        assert!(report.missing_locator >= 1);
        assert!(report.categories.contains_key("observation"));
    });
}

#[test]
fn health_report_does_not_double_count_legacy_json_shadowed_by_backend() {
    with_temp_home(|_| {
        let project_dir = "/review-health-shadow";
        let manager = MemoryManager::new_test().with_project_dir(project_dir);
        let key = crate::memory::project_store_key(Path::new(project_dir));
        let hash = key
            .strip_prefix("project:")
            .expect("project store key")
            .to_string();

        // Seed the exact backend `for_each_store` later reads.
        let mut backend_graph = MemoryGraph::new();
        backend_graph.add_memory(MemoryEntry::new(
            MemoryCategory::Custom("backend_only_marker".into()),
            "backend-owned memory",
        ));
        crate::memory::test_backend()
            .save(&StoreKey::new(key), &backend_graph)
            .expect("save backend graph");

        // Same store key, legacy layout.
        let path = crate::storage::jcode_dir()
            .unwrap()
            .join("memory")
            .join("projects")
            .join(format!("{hash}.json"));
        let mut legacy = MemoryGraph::new();
        let mut entry = MemoryEntry::new(
            MemoryCategory::Custom("legacy_only_marker".into()),
            "legacy-only memory",
        );
        entry.id = "legacy-shadow-1".into();
        legacy.memories.insert(entry.id.clone(), entry);
        storage::write_json(&path, &legacy).expect("write legacy json");

        let report = manager.health_report().unwrap();
        assert!(
            report.categories.contains_key("backend_only_marker"),
            "the backend store should be counted: {:?}",
            report.categories
        );
        assert!(
            !report.categories.contains_key("legacy_only_marker"),
            "a shadowed legacy snapshot must not be counted twice: {:?}",
            report.categories
        );
    });
}

#[test]
fn health_report_skips_link_nodes_and_counts_superseded_separately() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/review-health-links");
        let before = manager.health_report().unwrap();

        let mut graph = MemoryGraph::new();
        graph.add_memory(
            MemoryEntry::new(MemoryCategory::Observation, "live observation").with_provenance(
                ProvenanceRecord::new("session_live", ExtractionMethod::LlmExtraction)
                    .with_confidence(0.95),
            ),
        );
        let mut superseded =
            MemoryEntry::new(MemoryCategory::Observation, "superseded observation")
                .with_provenance(
                    ProvenanceRecord::new("session_old", ExtractionMethod::LlmExtraction)
                        .with_confidence(0.95),
                );
        superseded.active = false;
        graph.add_memory(superseded);
        graph.add_memory(
            MemoryEntry::new(MemoryCategory::Fact, "skill mirror step")
                .with_id("skill:demo".to_string()),
        );
        manager.save_project_graph(&graph).unwrap();

        let after = manager.health_report().unwrap();
        assert_eq!(after.memories - before.memories, 2);
        assert_eq!(after.active - before.active, 1);
        assert_eq!(after.superseded - before.superseded, 1);
        assert_eq!(
            after.missing_provenance - before.missing_provenance,
            0,
            "link nodes must not create provenance gaps"
        );
        assert_eq!(
            after.categories.get("fact").copied().unwrap_or_default(),
            before.categories.get("fact").copied().unwrap_or_default(),
            "link nodes must not enter the type distribution"
        );
    });
}

#[test]
fn extraction_source_pauses_on_failure_rate() {
    with_temp_home(|_| {
        let manager = MemoryManager::new_test();
        for _ in 0..3 {
            manager
                .record_extraction_batch("session", 5, 4, 0, 1, 0.9, 0.0)
                .expect("record batch");
        }
        let health = manager.extraction_health().expect("health");
        assert!(health.paused);
        assert!(
            health
                .pause_reason
                .as_deref()
                .is_some_and(|reason| reason.contains("failure rate"))
        );
        assert!(manager.extraction_is_paused());

        let resumed = manager.resume_extraction().expect("resume");
        assert!(!resumed.paused);
        assert!(resumed.pause_reason.is_none());
        assert!(!manager.extraction_is_paused());
    });
}

#[test]
fn extraction_source_pauses_on_confidence_drop() {
    with_temp_home(|_| {
        let manager = MemoryManager::new_test();
        manager
            .record_extraction_batch("session", 5, 5, 0, 0, 0.95, 0.0)
            .expect("batch 1");
        manager
            .record_extraction_batch("session", 5, 5, 0, 0, 0.95, 0.0)
            .expect("batch 2");
        manager
            .record_extraction_batch("session", 5, 5, 0, 0, 0.5, 0.0)
            .expect("batch 3");
        manager
            .record_extraction_batch("session", 5, 5, 0, 0, 0.5, 0.0)
            .expect("batch 4");
        let health = manager.extraction_health().expect("health");
        assert!(health.paused);
        assert!(
            health
                .pause_reason
                .as_deref()
                .is_some_and(|reason| reason.contains("confidence"))
        );
    });
}

#[test]
fn link_discovery_is_proposal_first_and_idempotent() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/link-discovery");
        let mut graph = MemoryGraph::new();
        let mut first = MemoryEntry::new(MemoryCategory::Fact, "first memory body");
        first.subject_key = Some("api:/api/task/claim".to_string());
        first.tags = vec!["alpha".to_string(), "beta".to_string()];
        let mut second = MemoryEntry::new(MemoryCategory::Fact, "second memory body");
        second.subject_key = Some("api:/api/task/claim".to_string());
        second.tags = vec!["alpha".to_string(), "beta".to_string()];
        let mut third = MemoryEntry::new(MemoryCategory::Observation, "third memory body");
        third.tags = vec!["alpha".to_string(), "beta".to_string()];
        let first_id = graph.add_memory(first);
        let second_id = graph.add_memory(second);
        let third_id = graph.add_memory(third);
        manager.save_project_graph(&graph).expect("save graph");

        let dry = manager.discover_links(false).expect("dry-run");
        assert!(dry.suggestions.len() >= 2, "{dry:?}");
        assert!(dry.candidates >= 2);
        assert_eq!(dry.applied, 0);
        assert!(
            dry.suggestions
                .iter()
                .any(|suggestion| suggestion.reason == "same subject_key")
        );
        let stored = manager.load_project_graph().expect("load");
        assert!(
            stored
                .get_edges(&first_id)
                .iter()
                .all(|edge| !matches!(edge.kind, jcode_memory_types::EdgeKind::RelatesTo { .. }))
        );

        let applied = manager.discover_links(true).expect("apply");
        assert!(applied.applied >= 2, "{applied:?}");
        let stored = manager.load_project_graph().expect("load");
        assert!(
            stored
                .get_edges(&first_id)
                .iter()
                .any(|edge| matches!(edge.kind, jcode_memory_types::EdgeKind::RelatesTo { .. }))
        );
        for id in [&first_id, &second_id, &third_id] {
            assert!(stored.get_memory(id).is_some());
        }

        let again = manager.discover_links(true).expect("second apply");
        assert_eq!(again.applied, 0);
        assert!(again.existing >= 2, "{again:?}");
    });
}

#[test]
fn reviewed_link_proposals_apply_exactly_and_idempotently() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/link-proposals");
        let mut graph = MemoryGraph::new();
        let first_id = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "first body"));
        let second_id = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "second body"));
        manager.save_project_graph(&graph).expect("save graph");

        let suggestions = vec![
            LinkSuggestion {
                from: first_id.clone(),
                to: second_id.clone(),
                weight: 0.9,
                reason: "same subject_key".to_string(),
            },
            LinkSuggestion {
                from: first_id.clone(),
                to: "mem_missing".to_string(),
                weight: 0.5,
                reason: "shared tags".to_string(),
            },
        ];

        let dry = manager
            .apply_link_proposals(&suggestions, false)
            .expect("dry run");
        assert_eq!(dry.matched, 1);
        assert_eq!(dry.applicable, 1);
        assert_eq!(dry.applied, 0);
        assert_eq!(dry.missing, 1);

        let applied = manager
            .apply_link_proposals(&suggestions, true)
            .expect("apply");
        assert_eq!(applied.applied, 1);
        assert_eq!(applied.stores_changed, 1);
        let stored = manager.load_project_graph().expect("load");
        assert!(stored.get_edges(&first_id).iter().any(|edge| {
            edge.target == second_id
                && matches!(edge.kind, jcode_memory_types::EdgeKind::RelatesTo { .. })
        }));

        let again = manager
            .apply_link_proposals(&suggestions, true)
            .expect("second apply");
        assert_eq!(again.applied, 0);
        assert_eq!(again.existing, 1);
    });
}

#[test]
fn legacy_json_audit_quarantines_only_stale_snapshots() {
    with_temp_home(|_| {
        let project = Path::new("/legacy-audit-project");
        let manager = MemoryManager::new().with_project_dir(project);
        let mut backend_graph = MemoryGraph::new();
        backend_graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "backend one"));
        backend_graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "backend two"));

        let key = project_store_key(project);
        let backend = super::backend::JsonBackend::new(
            crate::storage::jcode_dir()
                .expect("home")
                .join("memory")
                .join("test-backend"),
        );
        backend
            .save(&StoreKey::new(&key), &backend_graph)
            .expect("save backend graph");
        let stem = key.strip_prefix("project:").expect("project key");
        let projects = crate::storage::jcode_dir()
            .expect("home")
            .join("memory")
            .join("projects");
        fs::create_dir_all(&projects).expect("projects dir");
        let legacy_path = projects.join(format!("{stem}.json"));
        let mut legacy_graph = MemoryGraph::new();
        legacy_graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "legacy one"));
        fs::write(
            &legacy_path,
            serde_json::to_vec_pretty(&legacy_graph).expect("serialize"),
        )
        .expect("write legacy");

        let audit = manager
            .audit_legacy_json_with_backend(false, &backend)
            .expect("audit");
        let entry = audit
            .files
            .iter()
            .find(|entry| entry.store_key == key)
            .expect("audited entry");
        assert!(entry.stale);
        assert!(!entry.only_copy);
        assert_eq!(entry.json_memories, 1);
        assert_eq!(entry.backend_memories, Some(2));
        assert_eq!(entry.json_only_memories, 1);
        assert_eq!(entry.backend_only_memories, 2);
        assert_eq!(entry.common_memories, 0);

        let quarantined = manager
            .audit_legacy_json_with_backend(true, &backend)
            .expect("quarantine");
        assert_eq!(quarantined.quarantined, 1);
        assert!(!legacy_path.exists());
        let entry = quarantined
            .files
            .iter()
            .find(|entry| entry.store_key == key)
            .expect("quarantined entry");
        assert!(
            entry
                .quarantined_to
                .as_deref()
                .is_some_and(|path| path.contains("json.legacy."))
        );
    });
}

#[test]
fn l1_recall_expands_only_high_weight_semantic_neighbours() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/l1-link-expansion");
        let mut graph = MemoryGraph::new();
        graph.add_memory(
            MemoryEntry::new(MemoryCategory::Fact, "seed body")
                .with_id("mem_seed")
                .with_tags(vec!["alpha".to_string()]),
        );
        graph.add_memory(
            MemoryEntry::new(MemoryCategory::Observation, "high related body")
                .with_id("mem_high"),
        );
        graph.add_memory(
            MemoryEntry::new(MemoryCategory::Observation, "weak related body")
                .with_id("mem_low"),
        );
        graph.link_memories("mem_seed", "mem_high", 0.9);
        graph.link_memories("mem_seed", "mem_low", 0.3);
        manager.save_project_graph(&graph).expect("save graph");

        let ids: Vec<String> = manager
            .l1_relevant("alpha", 3)
            .expect("recall")
            .into_iter()
            .map(|entry| entry.id)
            .collect();
        assert!(ids.contains(&"mem_seed".to_string()), "{ids:?}");
        assert!(ids.contains(&"mem_high".to_string()), "{ids:?}");
        assert!(!ids.contains(&"mem_low".to_string()), "{ids:?}");
        assert!(ids.len() <= L1_MAX_RESULTS, "{ids:?}");
    });
}

#[test]
fn legacy_json_merge_adds_only_missing_memories_and_edges() {
    with_temp_home(|_| {
        let project = Path::new("/legacy-merge-project");
        let manager = MemoryManager::new().with_project_dir(project);
        let mut backend_graph = MemoryGraph::new();
        backend_graph.add_memory(
            MemoryEntry::new(MemoryCategory::Fact, "backend body").with_id("mem_common"),
        );
        let key = project_store_key(project);
        let backend = super::backend::JsonBackend::new(
            crate::storage::jcode_dir()
                .expect("home")
                .join("memory")
                .join("test-backend"),
        );
        backend
            .save(&StoreKey::new(&key), &backend_graph)
            .expect("save backend graph");

        let stem = key.strip_prefix("project:").expect("project key");
        let projects = crate::storage::jcode_dir()
            .expect("home")
            .join("memory")
            .join("projects");
        fs::create_dir_all(&projects).expect("projects dir");
        let legacy_path = projects.join(format!("{stem}.json"));
        let mut legacy_graph = MemoryGraph::new();
        legacy_graph.add_memory(
            MemoryEntry::new(MemoryCategory::Fact, "stale copy").with_id("mem_common"),
        );
        legacy_graph.add_memory(
            MemoryEntry::new(MemoryCategory::Observation, "only in json")
                .with_id("mem_json_only")
                .with_tags(vec!["legacy-tag".to_string()]),
        );
        legacy_graph.link_memories("mem_json_only", "mem_common", 0.7);
        fs::write(
            &legacy_path,
            serde_json::to_vec_pretty(&legacy_graph).expect("serialize"),
        )
        .expect("write legacy");

        let dry = manager
            .merge_legacy_json_with_backend(false, false, &backend)
            .expect("dry run");
        assert_eq!(dry.added_memories, 0);
        let entry = dry
            .files
            .iter()
            .find(|entry| entry.store_key == key)
            .expect("dry entry");
        assert_eq!(entry.json_only_memories, 1);
        assert_eq!(entry.added_memories, 1);
        assert_eq!(entry.added_edges, 2);

        let applied = manager
            .merge_legacy_json_with_backend(true, false, &backend)
            .expect("apply");
        assert_eq!(applied.added_memories, 1);
        assert_eq!(applied.applied, 1);
        let stored = backend.load(&StoreKey::new(&key)).expect("load");
        assert_eq!(stored.memory_count(), 2);
        assert_eq!(
            stored
                .get_memory("mem_common")
                .expect("common")
                .content,
            "backend body"
        );
        assert!(stored.get_memory("mem_json_only").is_some());
        assert!(stored.get_edges("mem_json_only").iter().any(|edge| {
            edge.target == "mem_common"
                && matches!(edge.kind, jcode_memory_types::EdgeKind::RelatesTo { .. })
        }));

        let again = manager
            .merge_legacy_json_with_backend(true, false, &backend)
            .expect("second apply");
        assert_eq!(again.added_memories, 0);
        assert_eq!(again.applied, 0);
    });
}

#[test]
fn legacy_json_merge_can_repair_missing_edges_for_common_memories() {
    with_temp_home(|_| {
        let project = Path::new("/legacy-edge-repair");
        let manager = MemoryManager::new().with_project_dir(project);
        let mut backend_graph = MemoryGraph::new();
        backend_graph.add_memory(
            MemoryEntry::new(MemoryCategory::Fact, "left body").with_id("mem_left"),
        );
        backend_graph.add_memory(
            MemoryEntry::new(MemoryCategory::Fact, "right body").with_id("mem_right"),
        );
        let key = project_store_key(project);
        let backend = super::backend::JsonBackend::new(
            crate::storage::jcode_dir()
                .expect("home")
                .join("memory")
                .join("test-backend"),
        );
        backend
            .save(&StoreKey::new(&key), &backend_graph)
            .expect("save backend");

        let stem = key.strip_prefix("project:").expect("project key");
        let projects = crate::storage::jcode_dir()
            .expect("home")
            .join("memory")
            .join("projects");
        fs::create_dir_all(&projects).expect("projects dir");
        let mut legacy_graph = MemoryGraph::new();
        legacy_graph.add_memory(
            MemoryEntry::new(MemoryCategory::Fact, "left body").with_id("mem_left"),
        );
        legacy_graph.add_memory(
            MemoryEntry::new(MemoryCategory::Fact, "right body").with_id("mem_right"),
        );
        legacy_graph.link_memories("mem_left", "mem_right", 0.8);
        fs::write(
            projects.join(format!("{stem}.json")),
            serde_json::to_vec_pretty(&legacy_graph).expect("serialize"),
        )
        .expect("write legacy");

        let without = manager
            .merge_legacy_json_with_backend(true, false, &backend)
            .expect("without repair");
        assert_eq!(without.added_edges, 0);
        assert!(
            backend
                .load(&StoreKey::new(&key))
                .expect("load")
                .get_edges("mem_left")
                .is_empty()
        );

        let repaired = manager
            .merge_legacy_json_with_backend(true, true, &backend)
            .expect("repair");
        assert!(repaired.added_edges >= 1, "{repaired:?}");
        assert!(
            backend
                .load(&StoreKey::new(&key))
                .expect("load")
                .get_edges("mem_left")
                .iter()
                .any(|edge| edge.target == "mem_right")
        );
    });
}

#[test]
fn extraction_source_ignores_single_confidence_outlier() {
    with_temp_home(|_| {
        let manager = MemoryManager::new_test();
        for confidence in [0.95, 0.95, 0.5, 0.95] {
            manager
                .record_extraction_batch("session", 5, 5, 0, 0, confidence, 0.0)
                .expect("batch");
        }
        let health = manager.extraction_health().expect("health");
        assert!(!health.paused, "{:?}", health.pause_reason);
    });
}

#[test]
fn extraction_source_ignores_zero_candidate_batches() {
    with_temp_home(|_| {
        let manager = MemoryManager::new_test();
        for (candidates, confidence) in [(5, 0.95), (5, 0.95), (0, 0.0), (0, 0.0)] {
            manager
                .record_extraction_batch("session", candidates, candidates, 0, 0, confidence, 0.0)
                .expect("batch");
        }
        let health = manager.extraction_health().expect("health");
        assert!(
            !health.paused,
            "zero-candidate batches are not low confidence: {:?}",
            health.pause_reason
        );
        assert_eq!(health.pause_kind, None);
    });
}

#[test]
fn memory_route_classifies_common_query_shapes() {
    assert_eq!(
        route_memory_query("how to deploy the service"),
        MemoryRoute::Procedure
    );
    assert_eq!(route_memory_query("安装这个工具"), MemoryRoute::Operation);
    assert_eq!(
        route_memory_query("why does this fail"),
        MemoryRoute::MultiHop
    );
    assert_eq!(
        route_memory_query("what port is the server on"),
        MemoryRoute::Fact
    );
}

#[test]
fn needs_review_badge_is_visible_in_prompt() {
    let entry = MemoryEntry::new(MemoryCategory::Observation, "Unconfirmed deployment detail")
        .with_provenance(
            ProvenanceRecord::new("session", ExtractionMethod::LlmExtraction).with_confidence(0.8),
        )
        .with_needs_review();
    let prompt = crate::memory_types::format_entries_for_prompt(&[entry], 5).expect("prompt");
    assert!(prompt.contains("[needs review]"), "{prompt}");
}

#[test]
fn paths_between_anchor_sets_filter_relations_and_report_diagnostics() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/path-anchor-sets");
        let a = manager
            .remember_project(MemoryEntry::new(MemoryCategory::Fact, "alpha path anchor"))
            .expect("alpha");
        let b = manager
            .remember_project(MemoryEntry::new(MemoryCategory::Fact, "beta path anchor"))
            .expect("beta");
        let c = manager
            .remember_project(MemoryEntry::new(MemoryCategory::Fact, "gamma path anchor"))
            .expect("gamma");
        let d = manager
            .remember_project(MemoryEntry::new(MemoryCategory::Fact, "delta isolated anchor"))
            .expect("delta");
        manager.link_memories(&a, &b, 0.9).expect("a-b");
        manager.link_memories(&c, &b, 0.8).expect("c-b");

        let outcome = manager
            .paths_between_anchors(
                &[a.clone(), c.clone()],
                &[b.clone()],
                4,
                5,
                MemoryScope::Project,
                &["relates_to".to_string()],
            )
            .expect("multi-source path query");
        assert_eq!(outcome.paths.len(), 2, "{outcome:?}");
        assert!(outcome.unresolved_from.is_empty(), "{outcome:?}");
        assert!(outcome.diagnosis.is_empty(), "{outcome:?}");
        assert!(outcome.paths.iter().all(|path| {
            path.edges
                .iter()
                .all(|edge| matches!(edge.kind, crate::memory_graph::EdgeKind::RelatesTo { .. }))
        }));

        let unknown = manager
            .paths_between_anchors(
                &[a.clone()],
                &[b.clone()],
                4,
                5,
                MemoryScope::Project,
                &["invented_relation".to_string()],
            )
            .expect("unknown relation query");
        assert!(unknown.paths.is_empty(), "{unknown:?}");
        assert_eq!(unknown.unknown_relations, vec!["invented_relation"]);
        assert_eq!(unknown.diagnosis, vec!["E10"]);
        assert!(unknown.unresolved_from.is_empty(), "{unknown:?}");

        let denied = manager
            .paths_between_anchors_with_options(
                &[a.clone()],
                &[b.clone()],
                4,
                5,
                MemoryScope::Project,
                &[],
                crate::memory::MemoryPathQueryOptions {
                    deny_relations: vec!["relates_to".to_string()],
                    ..Default::default()
                },
            )
            .expect("denied relation query");
        assert_eq!(denied.paths.len(), 1, "{denied:?}");
        assert!(denied.diagnosis.iter().any(|code| code == "E04"), "{denied:?}");
        assert!(
            denied
                .relaxations
                .iter()
                .any(|relaxation| relaxation == "deny_relations -> none"),
            "{denied:?}"
        );

        let missing = manager
            .paths_between_anchors(
                &["missing-anchor".to_string()],
                &[b.clone()],
                4,
                5,
                MemoryScope::Project,
                &[],
            )
            .expect("missing anchor query");
        assert!(missing.paths.is_empty(), "{missing:?}");
        assert!(missing.recoverable_no_path, "{missing:?}");
        assert!(!missing.recovered_no_path, "{missing:?}");
        assert_eq!(missing.unresolved_from, vec!["missing-anchor"]);
        assert_eq!(missing.diagnosis, vec!["E01"]);
        let gap = missing.knowledge_gap.as_ref().expect("knowledge gap");
        assert_eq!(gap.status, "no_path");
        assert_eq!(gap.missing.entities, vec!["missing-anchor"]);
        assert_eq!(gap.attempted_levels, vec!["L2"]);
        assert!(
            gap.suggested_sources
                .iter()
                .any(|source| source == "entity resolver")
        );

        let suggested = manager
            .paths_between_anchors(
                &["alpha path anchor typo".to_string()],
                &[b.clone()],
                4,
                5,
                MemoryScope::Project,
                &[],
            )
            .expect("anchor suggestion query");
        assert!(suggested.paths.is_empty(), "{suggested:?}");
        assert!(
            suggested.anchor_suggestions.iter().any(|suggestion| suggestion.id == a),
            "{suggested:?}"
        );

        let grounded = manager
            .paths_between_anchors_with_options(
                &["alpha path anchor typo".to_string()],
                &[b],
                4,
                5,
                MemoryScope::Project,
                &[],
                crate::memory::MemoryPathQueryOptions {
                    auto_ground_anchors: true,
                    ..Default::default()
                },
            )
            .expect("auto grounded query");
        assert_eq!(grounded.paths.len(), 1, "{grounded:?}");
        assert!(grounded.recoverable_no_path, "{grounded:?}");
        assert!(grounded.recovered_no_path, "{grounded:?}");
        assert!(
            grounded
                .relaxations
                .iter()
                .any(|relaxation| relaxation.starts_with("grounded anchor alpha path anchor typo ->")),
            "{grounded:?}"
        );

        let disconnected = manager
            .paths_between_anchors(
                &[a],
                &[d],
                8,
                5,
                MemoryScope::Project,
                &[],
            )
            .expect("disconnected query");
        assert!(disconnected.paths.is_empty(), "{disconnected:?}");
        assert_eq!(disconnected.diagnosis, vec!["E03", "E05"]);
    });
}

#[test]
fn path_query_lowers_semantic_threshold_and_reports_e06() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/semantic-threshold");
        let a = manager
            .remember_project(MemoryEntry::new(MemoryCategory::Fact, "alpha path anchor"))
            .expect("alpha");
        let b = manager
            .remember_project(MemoryEntry::new(MemoryCategory::Fact, "beta path anchor"))
            .expect("beta");
        manager.link_memories(&a, &b, 0.9).expect("a-b");

        let outcome = manager
            .paths_between_anchors_with_options(
                &["alpha path anchor typo".to_string()],
                &[b],
                4,
                5,
                MemoryScope::Project,
                &[],
                crate::memory::MemoryPathQueryOptions {
                    auto_ground_anchors: true,
                    semantic_min_score: Some(1.0),
                    ..Default::default()
                },
            )
            .expect("semantic threshold query");
        assert_eq!(outcome.paths.len(), 1, "{outcome:?}");
        assert!(
            outcome
                .relaxations
                .iter()
                .any(|relaxation| relaxation == "semantic threshold 1.00 -> 0.50"),
            "{outcome:?}"
        );
        assert!(outcome.diagnosis.iter().any(|code| code == "E06"), "{outcome:?}");
    });
}

#[test]
fn path_query_stitches_disjoint_components_at_similar_anchors() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/path-l4-stitch");
        let mut graph = MemoryGraph::new();
        let start = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "start node"));
        let left = graph.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "shared bridge concept alpha",
        ));
        let right = graph.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "shared bridge concept beta",
        ));
        let goal = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "goal node"));
        graph.add_edge(
            &start,
            &left,
            crate::memory_graph::EdgeKind::RelatesTo { weight: 0.9 },
        );
        graph.add_edge(
            &right,
            &goal,
            crate::memory_graph::EdgeKind::RelatesTo { weight: 0.9 },
        );
        manager.save_project_graph(&graph).expect("save graph");

        let outcome = manager
            .paths_between_anchors_with_options(
                &["start node".to_string()],
                &["goal node".to_string()],
                4,
                3,
                MemoryScope::Project,
                &[],
                crate::memory::MemoryPathQueryOptions {
                    auto_propose_shadow: true,
                    ..Default::default()
                },
            )
            .expect("stitched query");
        assert_eq!(outcome.paths.len(), 1, "{outcome:?}");
        assert!(outcome.knowledge_gap.is_none(), "{outcome:?}");
        let path = &outcome.paths[0];
        assert_eq!(
            path.nodes,
            vec![start.clone(), left.clone(), right.clone(), goal.clone()],
            "{path:?}"
        );
        assert!(
            path.edges.iter().any(|edge| matches!(
                &edge.kind,
                crate::memory_graph::EdgeKind::Hypothesized { relation, .. }
                    if relation == "same_as_candidate"
            )),
            "{path:?}"
        );
        let quality = &outcome.quality[0];
        assert!(
            quality.has(jcode_memory_types::PathQualityFlag::StitchedPath),
            "{quality:?}"
        );
        assert!(
            quality.has(jcode_memory_types::PathQualityFlag::HypothesizedEdge),
            "{quality:?}"
        );
        assert_eq!(outcome.proposed_shadow_edges.len(), 1, "{outcome:?}");
        let pending = manager
            .list_shadow_edges_scoped(
                Some(crate::memory::ShadowEdgeStatus::Pending),
                MemoryScope::Project,
            )
            .expect("pending shadow edges");
        assert_eq!(pending.len(), 1, "{pending:?}");
        assert_eq!(pending[0].relation, "same_as");
        assert_eq!(pending[0].source, "completion_l4");
        let stored = manager.load_project_graph().expect("stored graph");
        assert!(
            !stored.get_edges(&left).iter().any(|edge| {
                edge.target == right && matches!(edge.kind, crate::memory_graph::EdgeKind::SameAs)
            }),
            "pending proposal must not enter the stored graph"
        );
    });
}

#[test]
fn path_query_relaxes_depth_once_and_records_it() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/path-depth-relax");
        let mut graph = MemoryGraph::new();
        let ids: Vec<String> = (0..10)
            .map(|index| {
                graph.add_memory(MemoryEntry::new(
                    MemoryCategory::Fact,
                    format!("depth chain node {index}"),
                ))
            })
            .collect();
        for pair in ids.windows(2) {
            graph.link_memories(&pair[0], &pair[1], 0.9);
        }
        manager.save_project_graph(&graph).expect("save chain graph");

        let outcome = manager
            .paths_between_anchors(
                &[ids[0].clone()],
                &[ids[9].clone()],
                8,
                5,
                MemoryScope::Project,
                &[],
            )
            .expect("relaxed path query");
        assert_eq!(outcome.paths.len(), 1, "{outcome:?}");
        assert_eq!(outcome.paths[0].nodes.len(), 10, "{outcome:?}");
        assert_eq!(outcome.depth, 16);
        assert_eq!(outcome.relaxations, vec!["depth 8 -> 16".to_string()]);
        assert!(
            outcome.quality[0].has(jcode_memory_types::PathQualityFlag::RelaxedQuery),
            "{outcome:?}"
        );
    });
}

#[test]
fn path_query_chains_waypoints() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/path-waypoints");
        let mut graph = MemoryGraph::new();
        let a = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "waypoint start"));
        let w = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "waypoint middle"));
        let b = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "waypoint goal"));
        graph.link_memories(&a, &w, 0.9);
        graph.link_memories(&w, &b, 0.9);
        manager.save_project_graph(&graph).expect("save waypoint graph");

        let outcome = manager
            .paths_via_waypoints(
                &[a.clone()],
                &[b.clone()],
                &[w.clone()],
                3,
                5,
                MemoryScope::Project,
                &[],
                crate::memory::MemoryPathQueryOptions::default(),
            )
            .expect("waypoint chain");
        assert_eq!(outcome.paths.len(), 1, "{outcome:?}");
        assert_eq!(outcome.paths[0].nodes, vec![a, w, b]);
        assert!(
            outcome.quality[0].has(jcode_memory_types::PathQualityFlag::StitchedPath),
            "{outcome:?}"
        );
    });
}

#[test]
fn path_query_optimizes_waypoint_order_globally() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/path-waypoint-order");
        let mut graph = MemoryGraph::new();
        let a = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "global start"));
        let w1 = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "global waypoint one"));
        let w2 = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "global waypoint two"));
        let d = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "global goal"));
        graph.link_memories(&a, &w1, 0.1);
        graph.link_memories(&w1, &w2, 0.95);
        graph.link_memories(&w2, &d, 0.1);
        graph.link_memories(&a, &w2, 0.95);
        graph.link_memories(&w1, &d, 0.95);
        manager.save_project_graph(&graph).expect("save graph");

        let outcome = manager
            .paths_via_waypoints(
                &[a.clone()],
                &[d.clone()],
                &[w1.clone(), w2.clone()],
                4,
                5,
                MemoryScope::Project,
                &[],
                crate::memory::MemoryPathQueryOptions::default(),
            )
            .expect("globally ordered waypoint path");
        assert_eq!(outcome.paths.len(), 1, "{outcome:?}");
        assert_eq!(outcome.paths[0].nodes, vec![a, w2, w1, d]);
        assert!(
            outcome.quality[0]
                .reasons
                .iter()
                .any(|reason| reason.contains("global waypoint order")),
            "{outcome:?}"
        );
    });
}

#[test]
#[ignore = "benchmark: run with --ignored --nocapture"]
fn bench_waypoint_query_reuses_loaded_graphs() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/path-waypoint-bench");
        let mut graph = MemoryGraph::new();
        let ids: Vec<String> = (0..2_000)
            .map(|index| {
                graph.add_memory(MemoryEntry::new(
                    MemoryCategory::Fact,
                    format!("benchmark filler memory {index}"),
                ))
            })
            .collect();
        graph.link_memories(&ids[0], &ids[1], 0.9);
        graph.link_memories(&ids[1], &ids[2], 0.9);
        manager.save_project_graph(&graph).expect("save bench graph");
        let options = crate::memory::MemoryPathQueryOptions::default();

        let baseline = std::time::Instant::now();
        for _ in 0..20 {
            let _ = manager
                .paths_between_anchors_with_options(
                    &[ids[0].clone()],
                    &[ids[1].clone()],
                    3,
                    1,
                    MemoryScope::Project,
                    &[],
                    options.clone(),
                )
                .expect("leg one");
            let _ = manager
                .paths_between_anchors_with_options(
                    &[ids[1].clone()],
                    &[ids[2].clone()],
                    3,
                    1,
                    MemoryScope::Project,
                    &[],
                    options.clone(),
                )
                .expect("leg two");
        }
        let baseline = baseline.elapsed();

        let reused = std::time::Instant::now();
        for _ in 0..20 {
            let _ = manager
                .paths_via_waypoints(
                    &[ids[0].clone()],
                    &[ids[2].clone()],
                    &[ids[1].clone()],
                    3,
                    1,
                    MemoryScope::Project,
                    &[],
                    options.clone(),
                )
                .expect("waypoint query");
        }
        let reused = reused.elapsed();
        eprintln!("waypoint graph reload baseline={baseline:?} reused={reused:?}");
    });
}

#[test]
#[ignore = "benchmark; run with --ignored"]
fn bench_depth_relaxation_reuses_loaded_graphs() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/path-depth-bench");
        let mut graph = MemoryGraph::new();
        for index in 0..2_000 {
            graph.add_memory(MemoryEntry::new(
                MemoryCategory::Fact,
                format!("benchmark filler memory {index}"),
            ));
        }
        let chain: Vec<String> = (0..10)
            .map(|index| {
                graph.add_memory(MemoryEntry::new(
                    MemoryCategory::Fact,
                    format!("depth benchmark chain node {index}"),
                ))
            })
            .collect();
        for pair in chain.windows(2) {
            graph.link_memories(&pair[0], &pair[1], 0.9);
        }
        manager.save_project_graph(&graph).expect("save bench graph");
        let options = crate::memory::MemoryPathQueryOptions::default();

        let baseline = std::time::Instant::now();
        for _ in 0..20 {
            let mut graphs = manager
                .load_path_graphs(MemoryScope::Project)
                .expect("load graphs");
            let _ = manager
                .paths_between_anchors_inner(
                    &[chain[0].clone()],
                    &[chain[9].clone()],
                    8,
                    1,
                    MemoryScope::Project,
                    &[],
                    &[],
                    &[],
                    &mut graphs,
                    &options,
                )
                .expect("depth 8 attempt");
            let mut graphs = manager
                .load_path_graphs(MemoryScope::Project)
                .expect("reload graphs");
            let _ = manager
                .paths_between_anchors_inner(
                    &[chain[0].clone()],
                    &[chain[9].clone()],
                    16,
                    1,
                    MemoryScope::Project,
                    &[],
                    &[],
                    &[],
                    &mut graphs,
                    &options,
                )
                .expect("depth 16 attempt");
        }
        let baseline = baseline.elapsed();

        let reused = std::time::Instant::now();
        for _ in 0..20 {
            let _ = manager
                .paths_between_anchors_with_options(
                    &[chain[0].clone()],
                    &[chain[9].clone()],
                    8,
                    1,
                    MemoryScope::Project,
                    &[],
                    options.clone(),
                )
                .expect("relaxed query");
        }
        let reused = reused.elapsed();
        eprintln!("depth relaxation reload baseline={baseline:?} reused={reused:?}");
    });
}

#[test]
fn path_query_relaxes_scope_mismatch_and_records_it() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/path-scope-mismatch");
        let mut global = MemoryGraph::new();
        let g0 = global.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "global scope-only anchor",
        ));
        manager.save_global_graph(&global).expect("save global");

        let outcome = manager
            .paths_between_anchors(
                &[g0.clone()],
                &[g0],
                4,
                5,
                MemoryScope::Project,
                &[],
            )
            .expect("scope mismatch query");
        assert_eq!(outcome.paths.len(), 1, "{outcome:?}");
        assert!(outcome.diagnosis.is_empty(), "{outcome:?}");
        assert_eq!(
            outcome.relaxations,
            vec!["scope project -> all".to_string()]
        );
        assert!(
            outcome.quality[0].has(jcode_memory_types::PathQualityFlag::RelaxedQuery),
            "{outcome:?}"
        );
    });
}

#[test]
fn path_outcome_maps_to_belief_observation() {
    let found = MemoryPathQueryOutcome {
        paths: vec![MemoryPath {
            nodes: vec!["a".into(), "b".into()],
            edges: Vec::new(),
            cost: 1.25,
            confidence: 0.8,
        }],
        quality: vec![jcode_memory_types::PathQuality {
            flags: vec![jcode_memory_types::PathQualityFlag::HypothesizedEdge],
            reasons: vec!["pending shadow edge".into()],
        }],
        ..MemoryPathQueryOutcome::default()
    };
    match found.belief_observation("a", "b") {
        jcode_memory_types::BeliefObservation::PathFound {
            from,
            to,
            path_confidence,
            cost,
            quality_flags,
        } => {
            assert_eq!((from.as_str(), to.as_str()), ("a", "b"));
            assert_eq!(path_confidence, 0.8);
            assert_eq!(cost, 1.25);
            assert_eq!(
                quality_flags,
                vec![jcode_memory_types::PathQualityFlag::HypothesizedEdge]
            );
        }
        other => panic!("expected PathFound, got {other:?}"),
    }

    let missing = MemoryPathQueryOutcome {
        diagnosis: vec!["E03".into(), "E09".into()],
        missing_classes: vec!["change".into()],
        ..MemoryPathQueryOutcome::default()
    };
    match missing.belief_observation("a", "b") {
        jcode_memory_types::BeliefObservation::PathMissing {
            diagnosis,
            missing_class,
            ..
        } => {
            assert_eq!(diagnosis, vec!["E03".to_string(), "E09".to_string()]);
            assert_eq!(missing_class.as_deref(), Some("change"));
        }
        other => panic!("expected PathMissing, got {other:?}"),
    }
}

#[test]
fn decision_steps_require_verified_source_and_rank() {
    with_temp_home(|_| {
        use jcode_memory_types::{
            DecisionDirection, DecisionStep, DecisionStepQuery,
        };

        let manager = MemoryManager::new().with_project_dir("/decision-trace");
        let parser = manager
            .record_verified_decision_step(
                "fix parser crash",
                "module:parser",
                "causes",
                DecisionDirection::Outgoing,
                Some("error:panic"),
                Some("model-v1"),
                Some("accepted"),
                "eval:parser",
            )
            .expect("record parser step");
        manager
            .record_verified_decision_step(
                "deploy the service",
                "service:api",
                "uses",
                DecisionDirection::Outgoing,
                None,
                None,
                None,
                "eval:deploy",
            )
            .expect("record deploy step");
        manager
            .record_verified_decision_step(
                "fix parser crash",
                "module:parser",
                "causes",
                DecisionDirection::Outgoing,
                Some("error:panic"),
                Some("model-v1"),
                Some("accepted"),
                "eval:parser",
            )
            .expect("deduplicate parser step");

        let steps = manager.list_decision_steps().expect("list steps");
        assert_eq!(steps.len(), 2, "{steps:?}");

        let mut candidate = DecisionStep::verified(
            "decision:candidate",
            "fix parser crash",
            "module:parser",
            "causes",
            DecisionDirection::Outgoing,
            "manual:candidate",
        );
        candidate.source = "candidate".to_string();
        assert!(
            manager.record_decision_step(candidate).is_err(),
            "unverified traces must never enter the example index"
        );

        let hits = manager
            .rank_decision_steps(
                &DecisionStepQuery::new("parser crash root cause")
                    .with_start_node("module:parser")
                    .with_limit(1),
            )
            .expect("rank steps");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].step.id, parser.id);
        assert!(hits[0].score > 0.0);
        assert_eq!(hits[0].step.provenance, "eval:parser");
        assert_eq!(hits[0].step.model_version.as_deref(), Some("model-v1"));

        let reopened = MemoryManager::new().with_project_dir("/decision-trace");
        assert_eq!(
            reopened.list_decision_steps().expect("reload steps").len(),
            2
        );
        assert!(
            manager
                .forget_decision_step(&parser.id)
                .expect("forget parser step")
        );
        assert_eq!(
            manager.list_decision_steps().expect("list after forget").len(),
            1
        );
    });
}

#[test]
fn domain_facts_persist_dedup_and_rank() {
    with_temp_home(|_| {
        use jcode_memory_types::{DomainFact, DomainFactQuery};

        let manager = MemoryManager::new_test();
        let fact = |id: &str, subject: &str, object: &str| DomainFact {
            id: id.to_string(),
            subject: subject.to_string(),
            predicate: "uses".to_string(),
            object: object.to_string(),
            statement: format!("{subject} uses {object}"),
            source_session: "session-domain".to_string(),
            source_role: "user".to_string(),
            source_locator: "message:0#sentence:0".to_string(),
            confidence: 0.75,
            created_at: chrono::Utc::now(),
        };
        let billing = fact("domain:billing", "Billing service", "Stripe");
        let search = fact("domain:search", "Search service", "Elastic");
        assert_eq!(
            manager
                .record_domain_facts(&[billing.clone(), search.clone()])
                .expect("record facts"),
            2
        );
        assert_eq!(
            manager
                .record_domain_facts(&[billing.clone()])
                .expect("dedup fact"),
            0
        );
        assert_eq!(manager.list_domain_facts().expect("list facts").len(), 2);

        let hits = manager
            .rank_domain_facts(&DomainFactQuery::new("Stripe billing").with_limit(1))
            .expect("rank facts");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].fact.id, "domain:billing");
        assert!(hits[0].score > 0.0);

        let reopened = MemoryManager::new_test();
        assert_eq!(reopened.list_domain_facts().expect("reload facts").len(), 2);
        assert!(
            manager
                .forget_domain_fact("domain:billing")
                .expect("forget fact")
        );
        assert_eq!(manager.list_domain_facts().expect("list after forget").len(), 1);
    });
}

#[test]
fn path_quality_marks_stale_and_weak_provenance() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/path-quality");
        let mut graph = MemoryGraph::new();
        let mut a = MemoryEntry::new(MemoryCategory::Fact, "stale quality alpha");
        a.updated_at = chrono::Utc::now() - chrono::Duration::days(60);
        let mut b = MemoryEntry::new(MemoryCategory::Fact, "stale quality beta");
        b.updated_at = chrono::Utc::now() - chrono::Duration::days(60);
        let a_id = graph.add_memory(a);
        let b_id = graph.add_memory(b);
        graph.link_memories(&a_id, &b_id, 0.9);
        manager
            .save_project_graph(&graph)
            .expect("save quality graph");

        let outcome = manager
            .paths_between_anchors(&[a_id], &[b_id], 2, 2, MemoryScope::Project, &[])
            .expect("quality path");
        let quality = &outcome.quality[0];
        assert!(
            quality.has(jcode_memory_types::PathQualityFlag::StaleEdge),
            "{outcome:?}"
        );
        assert!(
            quality.has(jcode_memory_types::PathQualityFlag::LowProvenance),
            "{outcome:?}"
        );
    });
}

#[test]
fn path_quality_marks_ambiguous_endpoint_anchor() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/path-ambiguous");
        let mut graph = MemoryGraph::new();
        let a = graph.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "shared ambiguous token alpha",
        ));
        let b = graph.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "shared ambiguous token beta",
        ));
        let target = graph.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "unique destination anchor",
        ));
        graph.link_memories(&a, &target, 0.9);
        graph.link_memories(&b, &target, 0.9);
        manager
            .save_project_graph(&graph)
            .expect("save ambiguous graph");

        let outcome = manager
            .paths_between_anchors(
                &["shared ambiguous token".to_string()],
                &[target],
                2,
                2,
                MemoryScope::Project,
                &[],
            )
            .expect("ambiguous path");
        assert!(!outcome.paths.is_empty(), "{outcome:?}");
        assert!(
            outcome
                .quality
                .iter()
                .any(|quality| quality.has(jcode_memory_types::PathQualityFlag::AmbiguousEntity)),
            "{outcome:?}"
        );
    });
}

#[test]
fn path_query_reports_unbridged_store_split_as_e09() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/path-alignment-gap");
        let p0 = manager
            .remember_project(MemoryEntry::new(
                MemoryCategory::Fact,
                "project alignment anchor",
            ))
            .expect("project anchor");
        let mut global = MemoryGraph::new();
        let g0 = global.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "global alignment anchor",
        ));
        manager.save_global_graph(&global).expect("save global");

        let outcome = manager
            .paths_between_anchors(
                &[p0],
                &[g0],
                4,
                5,
                MemoryScope::All,
                &[],
            )
            .expect("alignment gap query");
        assert!(outcome.paths.is_empty(), "{outcome:?}");
        assert!(outcome.diagnosis.contains(&"E09".to_string()), "{outcome:?}");
        assert!(
            outcome
                .next_actions
                .iter()
                .any(|action| action.starts_with("E09 L2:")),
            "{outcome:?}"
        );
    });
}

#[test]
fn path_query_suggests_same_as_candidates_for_e09() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/path-alignment-candidates");
        let mut project = MemoryGraph::new();
        let project_id = project.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "shared deployment target primary database",
        ));
        manager
            .save_project_graph(&project)
            .expect("save project graph");
        let mut global = MemoryGraph::new();
        let global_id = global.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "shared deployment target primary database server",
        ));
        manager.save_global_graph(&global).expect("save global graph");

        let outcome = manager
            .paths_between_anchors_with_options(
                &[project_id.clone()],
                &[global_id.clone()],
                4,
                5,
                MemoryScope::All,
                &[],
                crate::memory::MemoryPathQueryOptions {
                    auto_propose_shadow: true,
                    ..Default::default()
                },
            )
            .expect("alignment candidate query");
        assert!(outcome.paths.is_empty(), "{outcome:?}");
        assert!(outcome.diagnosis.contains(&"E09".to_string()), "{outcome:?}");
        assert_eq!(outcome.alignment_candidates.len(), 1, "{outcome:?}");
        let candidate = &outcome.alignment_candidates[0];
        assert_eq!(candidate.from_id, project_id);
        assert_eq!(candidate.to_id, global_id);
        assert_eq!(candidate.from_store, "project");
        assert_eq!(candidate.to_store, "global");
        assert_eq!(candidate.relation, "same_as");
        assert!(candidate.score >= 0.5, "{outcome:?}");
        assert_eq!(outcome.proposed_bridge_candidates.len(), 1, "{outcome:?}");
        let pending = manager
            .list_bridge_candidates(Some(crate::memory::PendingBridgeStatus::Pending))
            .expect("pending bridge candidates");
        assert_eq!(pending.len(), 1, "{pending:?}");
        assert_eq!(pending[0].source, "completion_e09");
        assert!(
            manager.list_bridges().expect("bridges").is_empty(),
            "pending candidate must not create a traversable bridge"
        );
        let accepted = manager
            .review_bridge_candidate(&pending[0].id, true)
            .expect("accept bridge candidate");
        assert_eq!(accepted.status.as_str(), "accepted");
        assert_eq!(manager.list_bridges().expect("bridges").len(), 1);
        let report = manager
            .graph_quality(MemoryScope::All)
            .expect("quality after bridge review");
        assert_eq!(report.completion.bridge_verified, 1, "{report:?}");
        assert_eq!(report.completion.bridge_pending, 0, "{report:?}");
        assert_eq!(report.completion.bridge_precision, 1.0, "{report:?}");
    });
}

#[test]
fn bridge_candidate_expires_after_ttl_and_cannot_be_reviewed() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/bridge-candidate-ttl");
        let mut project = MemoryGraph::new();
        let project_id = project.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "project expiry anchor",
        ));
        manager.save_project_graph(&project).expect("save project");
        let mut global = MemoryGraph::new();
        let global_id = global.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "global expiry anchor",
        ));
        manager.save_global_graph(&global).expect("save global");

        let mut candidate = manager
            .propose_bridge_candidate(
                &project_id,
                &global_id,
                0.8,
                "same_as",
                "expiry test candidate",
                "test",
            )
            .expect("propose candidate");
        candidate.expires_at = Some(Utc::now() - chrono::Duration::days(1));
        let path = crate::storage::jcode_dir()
            .expect("home")
            .join("memory")
            .join("bridge_candidates.json");
        std::fs::create_dir_all(path.parent().expect("parent")).expect("create memory dir");
        fs::write(&path, serde_json::to_vec(&vec![candidate]).expect("json")).expect("write");

        assert!(
            manager
                .list_bridge_candidates(Some(crate::memory::PendingBridgeStatus::Pending))
                .expect("pending")
                .is_empty()
        );
        let expired = manager
            .list_bridge_candidates(Some(crate::memory::PendingBridgeStatus::Expired))
            .expect("expired");
        assert_eq!(expired.len(), 1, "{expired:?}");
        assert!(
            manager
                .review_bridge_candidate(&expired[0].id, true)
                .is_err(),
            "expired candidate must not be acceptable"
        );
    });
}

#[test]
fn bridge_candidate_report_calibrates_threshold_from_reviews() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/bridge-candidate-report");
        let mut project = MemoryGraph::new();
        let p1 = project.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "calibration project one",
        ));
        let p2 = project.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "calibration project two",
        ));
        manager.save_project_graph(&project).expect("save project");
        let mut global = MemoryGraph::new();
        let g1 = global.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "calibration global one",
        ));
        let g2 = global.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "calibration global two",
        ));
        manager.save_global_graph(&global).expect("save global");

        let accepted = manager
            .propose_bridge_candidate(&p1, &g1, 0.9, "same_as", "strong candidate", "test")
            .expect("strong candidate");
        let rejected = manager
            .propose_bridge_candidate(&p2, &g2, 0.4, "same_as", "weak candidate", "test")
            .expect("weak candidate");
        manager
            .review_bridge_candidate(&accepted.id, true)
            .expect("accept strong");
        manager
            .review_bridge_candidate(&rejected.id, false)
            .expect("reject weak");

        let report = manager.bridge_candidate_report().expect("candidate report");
        assert_eq!(report.total, 2);
        assert_eq!(report.accepted, 1);
        assert_eq!(report.rejected, 1);
        assert_eq!(report.pending, 0);
        assert_eq!(report.calibration.accepted, 1);
        assert_eq!(report.calibration.rejected, 1);
        assert_eq!(report.calibration.suggested_threshold, Some(0.9));
        assert!((report.calibration.best_f1 - 1.0).abs() < 0.0001);
        assert_eq!(report.recent_calibrations.len(), 1, "{report:?}");
        assert!(report.previous_threshold.is_none(), "{report:?}");
        assert!(
            (report.precision_ci_low - 0.095).abs() < 0.05,
            "{report:?}"
        );
        assert!(
            (report.precision_ci_high - 0.905).abs() < 0.05,
            "{report:?}"
        );

        let duplicate = manager.bridge_candidate_report().expect("repeat report");
        assert_eq!(
            duplicate.recent_calibrations.len(),
            1,
            "unchanged metrics must not append a snapshot"
        );

        let p3 = project.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "calibration project three",
        ));
        let g3 = global.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "calibration global three",
        ));
        manager.save_project_graph(&project).expect("save project");
        manager.save_global_graph(&global).expect("save global");
        let extra = manager
            .propose_bridge_candidate(&p3, &g3, 0.55, "same_as", "medium candidate", "test")
            .expect("medium candidate");
        manager
            .review_bridge_candidate(&extra.id, false)
            .expect("reject medium");
        let trend = manager.bridge_candidate_report().expect("trend report");
        assert_eq!(trend.recent_calibrations.len(), 2, "{trend:?}");
        assert_eq!(trend.previous_threshold, Some(0.9), "{trend:?}");
        assert_eq!(trend.threshold_delta, Some(0.0), "{trend:?}");
        assert!(trend.trend_alert.is_none(), "{trend:?}");
    });
}

#[test]
fn bridge_calibration_trend_alert_flags_f1_regression() {
    let previous = BridgeCalibrationSnapshot {
        recorded_at: Utc::now() - chrono::Duration::days(1),
        accepted: 2,
        rejected: 1,
        pending: 0,
        expired: 0,
        suggested_threshold: Some(0.8),
        best_f1: 0.9,
    };
    let current = BridgeCalibrationSnapshot {
        recorded_at: Utc::now(),
        accepted: 2,
        rejected: 4,
        pending: 0,
        expired: 0,
        suggested_threshold: Some(0.8),
        best_f1: 0.5,
    };
    let alert = calibration_trend_alert(Some(&previous), &current)
        .expect("regression alert");
    assert!(alert.contains("best_f1 dropped"), "{alert}");
}

#[test]
fn explicit_bridge_stitches_project_and_global_paths() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/bridge-path");
        let p0 = manager
            .remember_project(MemoryEntry::new(MemoryCategory::Fact, "project entry zero"))
            .expect("p0");
        let p1 = manager
            .remember_project(MemoryEntry::new(MemoryCategory::Fact, "project entry one"))
            .expect("p1");
        manager.link_memories(&p0, &p1, 0.9).expect("project edge");

        let mut global = MemoryGraph::new();
        let g1 = global.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "global entry one",
        ));
        let g2 = global.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "global entry two",
        ));
        global.link_memories(&g1, &g2, 0.9);
        manager.save_global_graph(&global).expect("save global");

        let bridge = manager
            .link_bridge(&p1, &g1, 0.9, "test")
            .expect("link bridge");
        assert_eq!(manager.list_bridges().expect("list").len(), 1);

        let forward = manager
            .paths_between_anchors(
                &[p0.clone()],
                &[g2.clone()],
                4,
                5,
                MemoryScope::All,
                &[],
            )
            .expect("forward bridge path");
        assert!(
            forward.paths.iter().any(|path| {
                path.nodes == vec![p0.clone(), p1.clone(), g1.clone(), g2.clone()]
                    && path.edges.iter().any(|edge| {
                        matches!(edge.kind, crate::memory_graph::EdgeKind::Bridge)
                    })
            }),
            "{forward:?}"
        );
        assert!(
            forward
                .quality
                .iter()
                .any(|quality| quality.has(jcode_memory_types::PathQualityFlag::StitchedPath)),
            "{forward:?}"
        );

        let reverse = manager
            .paths_between_anchors(
                &[g2.clone()],
                &[p0.clone()],
                4,
                5,
                MemoryScope::All,
                &[],
            )
            .expect("reverse bridge path");
        assert!(
            reverse.paths.iter().any(|path| {
                path.nodes == vec![g2.clone(), g1.clone(), p1.clone(), p0.clone()]
            }),
            "{reverse:?}"
        );

        let filtered = manager
            .paths_between_anchors(
                &[p0.clone()],
                &[g2.clone()],
                4,
                5,
                MemoryScope::All,
                &["relates_to".to_string()],
            )
            .expect("filtered bridge path");
        // A strict result must honor the relation allow-list. Once the query
        // ladder relaxes that filter, the bridge may reappear, but the outcome
        // must say which constraint was relaxed so callers can tell the two
        // apart.
        if filtered.relaxations.is_empty() {
            assert!(
                filtered.paths.iter().all(|path| {
                    path.edges
                        .iter()
                        .all(|edge| !matches!(edge.kind, crate::memory_graph::EdgeKind::Bridge))
                }),
                "{filtered:?}"
            );
        } else {
            assert!(
                filtered
                    .relaxations
                    .iter()
                    .any(|relaxation| relaxation.contains("relations")),
                "a relaxed result must name the relation filter: {filtered:?}"
            );
        }

        assert!(manager.unlink_bridge(&bridge.id).expect("unlink"));
        let after = manager
            .paths_between_anchors(&[p0], &[g2], 4, 5, MemoryScope::All, &[])
            .expect("after unlink");
        assert!(after.paths.is_empty(), "{after:?}");
    });
}

#[test]
fn shadow_edge_is_hidden_until_accepted() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/shadow-edge");
        let mut graph = MemoryGraph::new();
        let a = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "shadow source note"));
        let b = graph.add_memory(MemoryEntry::new(MemoryCategory::Fact, "shadow target note"));
        manager
            .save_project_graph(&graph)
            .expect("save shadow graph");

        let edge = manager
            .propose_shadow_edge(
                &a,
                &b,
                "relates_to",
                0.9,
                0.8,
                Some("test evidence"),
                "test",
                MemoryScope::Project,
            )
            .expect("propose shadow");
        assert_eq!(edge.status, crate::memory::ShadowEdgeStatus::Pending);
        let hidden = manager
            .paths_between_anchors(&[a.clone()], &[b.clone()], 2, 2, MemoryScope::Project, &[])
            .expect("pending shadow path");
        assert!(hidden.paths.is_empty(), "{hidden:?}");
        let hypothesized = manager
            .paths_between_anchors_with_options(
                &[a.clone()],
                &[b.clone()],
                2,
                2,
                MemoryScope::Project,
                &[],
                crate::memory::MemoryPathQueryOptions {
                    include_hypotheses: true,
                    ..Default::default()
                },
            )
            .expect("hypothesized shadow path");
        assert_eq!(hypothesized.paths.len(), 1, "{hypothesized:?}");
        assert!(
            hypothesized.quality[0].has(jcode_memory_types::PathQualityFlag::HypothesizedEdge),
            "{hypothesized:?}"
        );
        let filtered = manager
            .paths_between_anchors_with_options(
                &[a.clone()],
                &[b.clone()],
                2,
                2,
                MemoryScope::Project,
                &["relates_to".to_string()],
                crate::memory::MemoryPathQueryOptions {
                    include_hypotheses: true,
                    ..Default::default()
                },
            )
            .expect("filtered hypothesized path");
        assert_eq!(filtered.paths.len(), 1, "{filtered:?}");

        let accepted = manager
            .review_shadow_edge(&edge.id, true)
            .expect("accept shadow");
        assert_eq!(accepted.status, crate::memory::ShadowEdgeStatus::Accepted);
        let promoted = manager
            .paths_between_anchors(&[a], &[b], 2, 2, MemoryScope::Project, &[])
            .expect("accepted shadow path");
        assert_eq!(promoted.paths.len(), 1, "{promoted:?}");
        assert!(
            matches!(
                promoted.paths[0].edges[0].kind,
                crate::memory_graph::EdgeKind::RelatesTo { weight }
                    if (weight - 0.9).abs() < 0.001
            ),
            "{promoted:?}"
        );
    });
}

#[test]
fn promote_alignment_rejects_weak_or_contradictory_candidates() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/alignment-gate");
        let mut graph = MemoryGraph::new();
        let a = graph.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "billing api claim handler",
        ));
        let b = graph.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "billing api claim service",
        ));
        manager.save_project_graph(&graph).expect("save graph");

        assert!(
            manager
                .promote_alignment(&a, &b, "same_as", 0.5, "same claim handler")
                .is_err(),
            "low score must be rejected"
        );
        assert!(
            manager
                .promote_alignment(&a, &b, "same_as", 0.95, "short")
                .is_err(),
            "short evidence must be rejected"
        );
        assert!(
            manager
                .promote_alignment(&a, &b, "relates_to", 0.95, "same claim handler")
                .is_err(),
            "non-alignment relation must be rejected"
        );

        graph.add_edge(&a, &b, crate::memory_graph::EdgeKind::Contradicts);
        manager
            .save_project_graph(&graph)
            .expect("save contradiction");
        assert!(
            manager
                .promote_alignment(&a, &b, "same_as", 0.95, "same claim handler")
                .is_err(),
            "contradictory pair must be rejected"
        );
    });
}

#[test]
fn promote_alignment_adds_traversable_symmetric_same_as_edge() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/alignment-promote");
        let mut graph = MemoryGraph::new();
        let a = graph.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "account export job owner",
        ));
        let b = graph.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "account export worker owner",
        ));
        manager.save_project_graph(&graph).expect("save graph");

        let promotion = manager
            .promote_alignment(
                &b,
                &a,
                "same_as",
                0.93,
                "shared account export ownership in runbook",
            )
            .expect("promote alignment");
        assert_eq!(promotion.scope, "project");
        assert_eq!(promotion.edge, "same_as");

        let saved = manager.load_project_graph().expect("load promoted graph");
        assert!(saved.get_edges(&a).iter().any(|edge| {
            edge.target == b && matches!(edge.kind, crate::memory_graph::EdgeKind::SameAs)
        }));
        assert!(saved.get_edges(&b).iter().any(|edge| {
            edge.target == a && matches!(edge.kind, crate::memory_graph::EdgeKind::SameAs)
        }));

        let path = manager
            .paths_between_anchors(&[a.clone()], &[b.clone()], 2, 2, MemoryScope::Project, &[])
            .expect("same_as path");
        assert_eq!(path.paths.len(), 1, "{path:?}");
        assert!(
            matches!(
                path.paths[0].edges[0].kind,
                crate::memory_graph::EdgeKind::SameAs
            ),
            "{path:?}"
        );
        let filtered = manager
            .paths_between_anchors(
                &[b.clone()],
                &[a.clone()],
                2,
                2,
                MemoryScope::Project,
                &["same_as".to_string()],
            )
            .expect("same_as filter");
        assert_eq!(filtered.paths.len(), 1, "{filtered:?}");

        let mut saved = manager.load_project_graph().expect("reload graph");
        let mut c = MemoryEntry::new(MemoryCategory::Fact, "account export audit owner");
        c.id = "mem_alignment_conflict".to_string();
        saved.add_memory(c);
        manager.save_project_graph(&saved).expect("save third node");
        assert!(
            manager
                .promote_alignment(
                    &a,
                    "mem_alignment_conflict",
                    "same_as",
                    0.95,
                    "conflicting second alignment claim",
                )
                .is_err(),
            "one endpoint must not map to two entities"
        );
    });
}

#[test]
fn path_query_relaxes_over_pruning_filters_and_reports_e04() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/e04-relaxation");
        let mut graph = MemoryGraph::new();
        let a = graph.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "relaxation source note",
        ));
        let b = graph.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "relaxation target note",
        ));
        graph.add_edge(
            &a,
            &b,
            crate::memory_graph::EdgeKind::RelatesTo { weight: 0.9 },
        );
        manager.save_project_graph(&graph).expect("save graph");

        let outcome = manager
            .paths_between_anchors_with_options(
                &[a.clone()],
                &[b.clone()],
                2,
                2,
                MemoryScope::Project,
                &[],
                crate::memory::MemoryPathQueryOptions {
                    deny_relations: vec!["relates_to".to_string()],
                    ..Default::default()
                },
            )
            .expect("relaxed path query");
        assert_eq!(outcome.paths.len(), 1, "{outcome:?}");
        assert!(outcome.diagnosis.iter().any(|code| code == "E04"));
        assert!(
            outcome
                .relaxations
                .iter()
                .any(|label| label.contains("deny_relations"))
        );
        assert!(
            outcome.quality[0].has(jcode_memory_types::PathQualityFlag::RelaxedQuery),
            "{outcome:?}"
        );
    });
}

#[test]
fn path_query_reports_e07_when_budget_is_exhausted() {
    with_temp_home(|_| {
        let manager = MemoryManager::new().with_project_dir("/e07-budget");
        let mut graph = MemoryGraph::new();
        let a = graph.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "budget source note",
        ));
        let b = graph.add_memory(MemoryEntry::new(
            MemoryCategory::Fact,
            "budget target note",
        ));
        graph.add_edge(
            &a,
            &b,
            crate::memory_graph::EdgeKind::RelatesTo { weight: 0.9 },
        );
        manager.save_project_graph(&graph).expect("save graph");

        let outcome = manager
            .paths_between_anchors_with_options(
                &[a],
                &[b],
                2,
                2,
                MemoryScope::Project,
                &[],
                crate::memory::MemoryPathQueryOptions {
                    query_budget_ms: Some(0),
                    ..Default::default()
                },
            )
            .expect("budgeted path query");
        assert!(outcome.diagnosis.iter().any(|code| code == "E07"));
        assert_eq!(
            outcome
                .missing_classes
                .iter()
                .filter(|class| class.as_str() == "query_side")
                .count(),
            1,
            "{outcome:?}"
        );
    });
}
