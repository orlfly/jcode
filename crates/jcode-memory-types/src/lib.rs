#![deny(unsafe_code)]

pub mod engineering_ontology;
pub use engineering_ontology::{
    AlphaDef, AlphaStateDef, BfoCategory, ConcernDef, EngineeringClassDef, EngineeringEntity,
    EngineeringGraph, EngineeringOntology, EngineeringPath, EngineeringPropertyDef,
    EngineeringProvenance, EngineeringRelation, EngineeringRelationDef, EngineeringReleaseGate,
    EngineeringStructureMetrics, EngineeringValidationIssue, EngineeringValidationReport,
    EntityStatus, PropertyValueKind, default_engineering_ontology,
};

pub mod path_plan;
pub use path_plan::{
    PLAN_DEPTH_LIMIT, PLAN_SIDE_EFFECT_CONFIDENCE_FLOOR, PLAN_TASK_LIMIT, PathPlan, PathPlanTask,
    PlanActionType, PlanExecutionReport, PlanGateSeverity, PlanQualityIssue, PlanQualityReport,
    PlanRisk, PlanTaskObservation, PlanTaskOutcome, PlanTaskState, PlanVerificationQuery,
    apply_plan_feedback, build_path_plan,
};

pub mod path_diagnosis;
pub use path_diagnosis::{
    CompletionLevel, CompletionStep, KnowledgeGap, KnowledgeGapMissing, PathDiagnosisCode,
    PathMissingClass, completion_plan, missing_classes_for, next_actions_for,
};

pub mod path_completion;
pub use path_completion::{
    COMPLETION_MAX_NEW_EDGES, COMPLETION_MIN_CONFIDENCE, COMPLETION_TTL_DAYS, CompletionEdge,
    CompletionPromotionError, CompletionRejection, CompletionRejectionCode, CompletionWriteReport,
    is_llm_source,
};

pub mod path_quality;
pub use path_quality::{PathQuality, PathQualityFlag};

pub mod path_query;
pub use path_query::{
    PathGraphKind, PathObjective, PathQuery, PathQueryCompileReport, PathQueryConstraints,
    PathQueryScope, compile_path_query_json,
};

pub mod task_frame;
pub use task_frame::{
    TaskAnchor, TaskAnchorRole, TaskConstraint, TaskFrame, TaskFrameCompileReport, TaskIntent,
    compile_task_frame_json,
};

pub mod grounding;
pub use grounding::{
    AmbiguityRejection, AmbiguityResolution, ConceptCandidate, FrameGrounding,
    GROUNDING_ACCEPT_SCORE, GROUNDING_AMBIGUOUS_SCORE, GROUNDING_MAX_CANDIDATES, GroundingStatus,
    MentionGrounding, disambiguate_by_concept_path, ground_mention, ground_task_frame,
    resolve_frame_ambiguities,
};

pub mod waypoint;
pub use waypoint::{
    BEAM_WIDTH, MAX_FILTER_SUGGESTIONS, MAX_WAYPOINTS, WaypointCandidate, WaypointFilterSuggestion,
    generate_waypoint_candidates,
};

pub mod path_pattern;
pub use path_pattern::{PathDirection, PathOutputKind, PathPattern, pattern_for_intent};

pub mod physical_plan;
pub use physical_plan::{PhysicalPlan, PlanStage, StageKind, compile_physical_plan};

pub mod plan_validation;
pub use plan_validation::{
    MAX_PHYSICAL_DEPTH, MAX_REPAIR_ATTEMPTS, PlanAudit, PlanFinding, PlanRepair,
    validate_and_repair, validate_physical_plan,
};

pub mod task_normalization;
pub use task_normalization::{
    MAX_NORMALIZED_SEGMENTS, NormalizedSegment, NormalizedTask, Resolution, Substitution,
    normalize_task_text,
};

pub mod observation;
pub use observation::{
    CostBreakdown, Observation, ObservationDiagnostic, ObservationEdge, ObservationNode,
    ObservationPath, audit_observation_plan, observation_from_graph_paths, observation_gates,
    observe_path, with_diagnostics,
};

pub mod decision;
pub use decision::{Decision, DecisionAction, DecisionSignals, select_next_action};

pub mod belief;
pub use belief::{
    BeliefObservation, BeliefState, BeliefStep, DEFAULT_PRUNE_THRESHOLD, Hypothesis,
    update_confidence,
};

pub mod decision_trace;
pub use decision_trace::{
    DecisionDirection, DecisionStep, DecisionStepMatch, DecisionStepQuery, rank_decision_steps,
};

pub mod domain_fact;
pub use domain_fact::{DomainFact, DomainFactMatch, DomainFactQuery, rank_domain_facts};

pub mod reward;
pub use reward::{RewardSignals, RewardWeights, quality_penalty, quality_signal, shaped_reward};

pub mod ontology_gate;
pub use ontology_gate::{
    OntologyGateDecision, OntologyGateExit, SixQuestionSignals, route_ontology_definition,
};

pub mod graph;
pub use graph::{
    ClusterEntry, Edge, EdgeKind, GRAPH_VERSION, GraphMetadata, MemoryGraph, MemoryPath,
    MemoryPathEdge, TagEntry,
};

pub mod instance;
pub use instance::{
    ExtractionMethod, IdentityMetadata, LifecycleMetadata, MemoryReviewState, MemoryStatus,
    ProvenanceRecord, default_lifecycle_transition_table,
};

pub mod layered;
pub mod memory_class;
pub mod ontology;
pub use memory_class::{
    CORE_MEMORY_CLASS_IDS, core_class_for_category, core_memory_class, core_memory_classes,
    is_core_category, is_core_memory_class, strip_core_types,
};
pub use ontology::{
    Activity, ActivityStep, ActivityTrigger, ArtifactKind, Condition, DEFAULT_ONTOLOGY_ID,
    DEFAULT_ONTOLOGY_VERSION, DecayPolicy, EVENT_CONTRADICT, EVENT_DEDUP, EVENT_FINALIZE,
    EVENT_LINK, EVENT_REMEMBER, EVENT_SUPERSEDE, EVENT_TAG, EVENT_TOPIC_CHANGE, EVENT_TURN_TICK,
    EVENT_UNTAG, EVENT_UPSERT, Effect, LINK_GOAL, LINK_PREFIXES, LINK_SKILL, LifecyclePolicy,
    LifecycleTransition, Ontology, OntologyType, PropertyDef, PropertyKind, REL_CONTRADICTS,
    REL_DERIVED_FROM, REL_HAS_TAG, REL_IN_CLUSTER, REL_RELATES_TO, REL_SUPERSEDES, RULE_CONTRADICT,
    RULE_DEDUP_REINFORCE, RULE_LINK, RULE_REJECT, RULE_REMEMBER, RULE_SUPERSEDE, RULE_TAG,
    RULE_UNTAG, RULE_UPSERT, RULE_WRITE_RECONCILE, RelationshipDef, Rule, ScoringPolicy,
    TYPE_CONTRACT, TYPE_CORRECTION, TYPE_ENTITY, TYPE_ENV_FACT, TYPE_OBSERVATION, TYPE_PREFERENCE,
    TYPE_PROCESS_RULE, TrustMultiplier, WeightRange, artifact_kind_for_id, artifact_kinds,
    configure_artifact_kinds, default_artifact_kinds, default_event_names, default_ontology,
    is_link_id, register_artifact_kind, validate_default_ontology,
};

pub mod reconcile;
pub use reconcile::{
    MAX_RELATED, MIN_MEANINGFUL_MEMORY_LEN, REINFORCE_AT, RELATE_AT, ReconcileAction,
    ReconcileOutcome, SUPERSEDE_AT, derive_subject_key, detect_conflict, is_admitted_tag,
    lexical_similarity, noise_reason, prepare_for_write, reconcile, reconcile_with_thresholds,
    same_subject, sanitize_tags,
};

pub mod rule_engine;
pub use rule_engine::{
    RuleContext, RulePlan, RuleSkip, apply_entry_effects, apply_graph_effects,
    declared_effect_kinds, dispatch_event, evaluate_condition, rule_for_event,
};

pub mod activity;
pub use activity::{ScheduleEvent, ScheduledActivity, describe_step, schedule, steps_of_kind};

pub mod actions;
pub use actions::{
    ActionArtifactBinding, ActionOutcome, ChangeProposal, ConfirmationGate, MemoryActionSpec,
    MemoryActionTarget, MemoryEffect, MemoryRole, check_preconditions, evaluate_gates,
    requires_confirmation,
};

pub mod backend;
pub use backend::{GraphBackend, GraphMutation, StoreKey, apply_mutations_in_place};

pub mod review;
pub use review::{
    AUTO_ADMIT_CONFIDENCE, AdmissionTier, ChangeLevel, MemoryReviewItem, REVIEW_BADGE_CONFIDENCE,
    ReviewRecommendation, ReviewStatus, admission_tier, diff_entries,
};

pub mod migration;
pub use migration::{
    MigrationReport, MigrationState, MigrationStep, OntologyApplyReport, OntologyOp, OntologyPatch,
    OntologySnapshot, SplitRule, TypePatch, apply_migrations, apply_patch, classify_residual_type,
    describe_ontology, ontology_content_hash, reconcile_thresholds, validate_ontology,
};

pub mod validation;
pub use validation::{
    Severity, ValidationIssue, ValidationReport, validate_action as validate_memory_action,
    validate_graph, validate_new_entry,
};

use std::time::Instant;

/// Represents current memory system activity.
#[derive(Debug, Clone)]
pub struct MemoryActivity {
    /// Current state of the memory system.
    pub state: MemoryState,
    /// When the current state was entered, used for elapsed time display and staleness detection.
    pub state_since: Instant,
    /// Pipeline progress for the per-turn search, verify, inject, maintain flow.
    pub pipeline: Option<PipelineState>,
    /// Recent events, most recent first.
    pub recent_events: Vec<MemoryEvent>,
}

impl MemoryActivity {
    pub fn is_processing(&self) -> bool {
        !matches!(self.state, MemoryState::Idle)
            || self
                .pipeline
                .as_ref()
                .map(PipelineState::has_running_step)
                .unwrap_or(false)
    }
}

/// Status of a single pipeline step.
#[derive(Debug, Clone, PartialEq)]
pub enum StepStatus {
    Pending,
    Running,
    Done,
    Error,
    Skipped,
}

/// Result data for a completed pipeline step.
#[derive(Debug, Clone)]
pub struct StepResult {
    pub summary: String,
    pub latency_ms: u64,
}

/// Tracks the 4-step per-turn memory pipeline: search, verify, inject, maintain.
#[derive(Debug, Clone)]
pub struct PipelineState {
    pub search: StepStatus,
    pub search_result: Option<StepResult>,
    pub verify: StepStatus,
    pub verify_result: Option<StepResult>,
    pub verify_progress: Option<(usize, usize)>,
    pub inject: StepStatus,
    pub inject_result: Option<StepResult>,
    pub maintain: StepStatus,
    pub maintain_result: Option<StepResult>,
    pub started_at: Instant,
}

impl PipelineState {
    pub fn new() -> Self {
        Self {
            search: StepStatus::Pending,
            search_result: None,
            verify: StepStatus::Pending,
            verify_result: None,
            verify_progress: None,
            inject: StepStatus::Pending,
            inject_result: None,
            maintain: StepStatus::Pending,
            maintain_result: None,
            started_at: Instant::now(),
        }
    }

    pub fn is_complete(&self) -> bool {
        matches!(
            (&self.search, &self.verify, &self.inject, &self.maintain),
            (
                StepStatus::Done | StepStatus::Error | StepStatus::Skipped,
                StepStatus::Done | StepStatus::Error | StepStatus::Skipped,
                StepStatus::Done | StepStatus::Error | StepStatus::Skipped,
                StepStatus::Done | StepStatus::Error | StepStatus::Skipped,
            )
        )
    }

    pub fn has_running_step(&self) -> bool {
        matches!(self.search, StepStatus::Running)
            || matches!(self.verify, StepStatus::Running)
            || matches!(self.inject, StepStatus::Running)
            || matches!(self.maintain, StepStatus::Running)
    }
}

impl Default for PipelineState {
    fn default() -> Self {
        Self::new()
    }
}

/// State of the memory sidecar.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum MemoryState {
    /// Idle, no activity.
    #[default]
    Idle,
    /// Running embedding search.
    Embedding,
    /// Sidecar checking relevance.
    SidecarChecking { count: usize },
    /// Found relevant memories.
    FoundRelevant { count: usize },
    /// Extracting memories from conversation.
    Extracting { reason: String },
    /// Background maintenance or gardening of the memory graph.
    Maintaining { phase: String },
    /// Agent is actively using a memory tool.
    ToolAction { action: String, detail: String },
}

/// A memory system event.
#[derive(Debug, Clone)]
pub struct MemoryEvent {
    /// Type of event.
    pub kind: MemoryEventKind,
    /// When it happened.
    pub timestamp: Instant,
    /// Optional details.
    pub detail: Option<String>,
}

#[derive(Debug, Clone)]
pub struct InjectedMemoryItem {
    pub section: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub enum MemoryEventKind {
    /// Embedding search started.
    EmbeddingStarted,
    /// Embedding search completed.
    EmbeddingComplete { latency_ms: u64, hits: usize },
    /// Sidecar started checking.
    SidecarStarted,
    /// Sidecar found memory relevant.
    SidecarRelevant { memory_preview: String },
    /// Sidecar found memory not relevant.
    SidecarNotRelevant,
    /// Sidecar call completed with latency.
    SidecarComplete { latency_ms: u64 },
    /// Memory was surfaced to main agent.
    MemorySurfaced { memory_preview: String },
    /// Memory payload was injected into model context.
    MemoryInjected {
        count: usize,
        prompt_chars: usize,
        age_ms: u64,
        preview: String,
        items: Vec<InjectedMemoryItem>,
    },
    /// Background maintenance started.
    MaintenanceStarted { verified: usize, rejected: usize },
    /// Background maintenance discovered or strengthened links.
    MaintenanceLinked { links: usize },
    /// Background maintenance adjusted confidence.
    MaintenanceConfidence { boosted: usize, decayed: usize },
    /// Background maintenance refined clusters.
    MaintenanceCluster { clusters: usize, members: usize },
    /// Background maintenance inferred or applied a shared tag.
    MaintenanceTagInferred { tag: String, applied: usize },
    /// Background maintenance detected a gap.
    MaintenanceGap { candidates: usize },
    /// Background maintenance completed.
    MaintenanceComplete { latency_ms: u64 },
    /// Extraction started.
    ExtractionStarted { reason: String },
    /// Extraction completed.
    ExtractionComplete { count: usize },
    /// Error occurred.
    Error { message: String },
    /// Agent stored a memory via tool.
    ToolRemembered {
        content: String,
        scope: String,
        category: String,
    },
    /// Agent recalled or searched memories via tool.
    ToolRecalled { query: String, count: usize },
    /// Agent forgot a memory via tool.
    ToolForgot { id: String },
    /// Agent tagged a memory via tool.
    ToolTagged { id: String, tags: String },
    /// Agent linked memories via tool.
    ToolLinked { from: String, to: String },
    /// Agent listed memories via tool.
    ToolListed { count: usize },
    /// Ontology-driven rule engine applied at least one effect.  Payload
    /// describes the plan summary so the activity log can correlate rule
    /// activity with the originating event.
    RuleApplied { detail: String },
    /// Ontology-driven rule engine skipped one or more rules.  Payload is a
    /// human-readable explanation useful for diagnostics.
    RuleSkip { detail: String },
}

// Persistent memory model and pure search helpers.
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// Trust levels for memories
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
#[derive(Default)]
pub enum TrustLevel {
    /// User explicitly stated this
    High,
    /// Observed from user behavior
    #[default]
    Medium,
    /// Inferred by the agent
    Low,
}

impl TrustLevel {
    /// Map legacy trust level to a provenance confidence suitable for LLM-extracted memories.
    pub fn provenance_confidence(self) -> f32 {
        match self {
            TrustLevel::High => 0.95,
            TrustLevel::Medium => 0.80,
            TrustLevel::Low => 0.70,
        }
    }
}

/// A reinforcement breadcrumb tracking when/where a memory was reinforced
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Reinforcement {
    pub session_id: String,
    pub message_index: usize,
    pub timestamp: DateTime<Utc>,
}

/// Metadata for a link node that mirrors an external artifact (goal, skill).
///
/// Skill mirrors are not ordinary knowledge instances, so they carry the
/// versioned facts the reconciler needs to keep the artifact and the graph in
/// sync: content hash, declared/resolved evidence, sync state and health.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ArtifactMetadata {
    /// Artifact kind, currently `skill` or `goal`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub kind: String,
    /// On-disk location of the artifact source, when it has one.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub path: String,
    /// Hash of the full artifact source (name + description + body + evidence).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub content_hash: String,
    /// Hash of the description only, for cheap pointer drift checks.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description_hash: String,
    /// `pending`, `synced`, `failed` or `stale`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sync_state: String,
    /// `ok`, `partial` or `needs_review`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub health: String,
    /// Ontology id/version the evidence set was resolved against.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub ontology_id: String,
    #[serde(default)]
    pub ontology_version: u32,
    /// Evidence ids declared by the artifact source.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub declared_evidence: Vec<String>,
    /// Evidence ids that resolved to a live node in any accessible store.
    ///
    /// A skill's `evidence:` list is global, so this list is canonical even
    /// when individual mirrors only have local `derived_from` edges.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub resolved_evidence: Vec<String>,
    /// Last successful reconciliation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synced_at: Option<DateTime<Utc>>,
}

/// Retrieval, injection and outcome counters for one memory instance.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct MemoryMetrics {
    /// Times this memory was selected as a retrieval candidate.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub retrieval_count: u32,
    /// Times this memory was actually injected into a model context.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub injection_count: u32,
    /// Last time this memory was selected as a retrieval candidate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_retrieved_at: Option<DateTime<Utc>>,
    /// Last time this memory was actually injected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_injected_at: Option<DateTime<Utc>>,
    /// Successful downstream outcomes attributed to this memory.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub outcome_successes: u32,
    /// Failed or cancelled downstream outcomes attributed to this memory.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub outcome_failures: u32,
}

impl MemoryMetrics {
    pub fn is_empty(&self) -> bool {
        self.retrieval_count == 0
            && self.injection_count == 0
            && self.last_retrieved_at.is_none()
            && self.last_injected_at.is_none()
            && self.outcome_successes == 0
            && self.outcome_failures == 0
    }
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

/// A single memory entry
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemoryEntry {
    pub id: String,
    pub category: MemoryCategory,
    pub content: String,
    pub tags: Vec<String>,
    /// Pre-normalized lowercase search text for content + tags.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub search_text: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub access_count: u32,
    pub source: Option<String>,
    /// Trust level for this memory
    #[serde(default)]
    pub trust: TrustLevel,
    /// Consolidation strength (how many times this was reinforced)
    #[serde(default)]
    pub strength: u32,
    /// Whether this memory is active or superseded
    #[serde(default = "default_active")]
    pub active: bool,
    /// ID of memory that superseded this one
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    /// Reinforcement provenance (breadcrumbs of when/where this was reinforced)
    #[serde(default)]
    pub reinforcements: Vec<Reinforcement>,
    /// Embedding vector for similarity search (384 dimensions for MiniLM)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    /// Identifier of the embedding model that produced `embedding`, e.g.
    /// "minilm-l6-v2" (local) or "openai:text-embedding-3-small". `None` means
    /// the legacy local MiniLM model (memories written before model tagging).
    /// Used to keep dense similarity comparisons within a single vector space:
    /// only embeddings from the active model are compared; mismatched memories
    /// remain reachable via lexical (BM25) search and RRF fusion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_model: Option<String>,
    /// Confidence score (0.0-1.0) - decays over time, boosted by use
    #[serde(default = "default_confidence")]
    pub confidence: f32,
    /// Provenance metadata: source, extraction method, confidence, timestamp.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<ProvenanceRecord>,
    /// Lifecycle metadata: status, effective windows, deprecation.
    #[serde(default)]
    pub lifecycle: LifecycleMetadata,
    /// Review state: mid-confidence admission badge or pending review linkage.
    #[serde(default, skip_serializing_if = "MemoryReviewState::is_empty")]
    pub review: MemoryReviewState,
    /// Critical memories require confirmation for destructive updates.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub critical: bool,
    /// Identity keys and aliases for entity disambiguation.
    #[serde(default)]
    pub identity: IdentityMetadata,
    /// Normalized retrieval key for this instance, e.g. `api:/api/task/claim`,
    /// `host:localhost:1337`, `file:crates/jcode-base/src/memory.rs`,
    /// `task:#157`, `mr:!358`, `skill:optimization`.
    ///
    /// Stamped at write time by `reconcile::prepare_for_write` when absent. It
    /// is the deterministic anchor that local (L1) recall and write-time
    /// reconciliation use instead of embeddings: two instances with the same
    /// subject are about the same thing even when their wording differs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_key: Option<String>,
    /// Versioned metadata for external artifact link nodes (`goal:`/`skill:`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<ArtifactMetadata>,
    /// Retrieval, injection and outcome counters. Kept separate from
    /// `access_count`, which also counts write-time touches.
    #[serde(default, skip_serializing_if = "MemoryMetrics::is_empty")]
    pub metrics: MemoryMetrics,
    /// Structured metadata for typed/link nodes.
    ///
    /// Ordinary extracted memories leave this empty. Skill index nodes use it
    /// for stable part kind, section, order, language and source fields, so
    /// consumers do not have to parse ids or tags.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub properties: BTreeMap<String, serde_json::Value>,
}

/// Model id used for memories embedded before model tagging existed. These were
/// all produced by the local all-MiniLM-L6-v2 model.
pub const LEGACY_EMBEDDING_MODEL: &str = "minilm-l6-v2";

impl MemoryEntry {
    /// The embedding model id for this entry, treating an untagged (`None`)
    /// embedding as the legacy local MiniLM model.
    pub fn effective_embedding_model(&self) -> &str {
        self.embedding_model
            .as_deref()
            .unwrap_or(LEGACY_EMBEDDING_MODEL)
    }

    /// Whether this entry's embedding was produced by `model` (legacy-aware).
    pub fn embedding_matches_model(&self, model: &str) -> bool {
        self.embedding.is_some() && self.effective_embedding_model() == model
    }
}

fn default_confidence() -> f32 {
    1.0
}

fn default_active() -> bool {
    true
}

fn new_memory_id() -> String {
    let ts = Utc::now().timestamp_millis();
    let rand: u64 = rand::random();
    format!("mem_{ts}_{rand}")
}

impl MemoryEntry {
    pub fn new(category: MemoryCategory, content: impl Into<String>) -> Self {
        let now = Utc::now();
        let content = content.into();
        Self {
            id: new_memory_id(),
            category,
            search_text: normalize_memory_search_text(&content, &[]),
            content,
            tags: Vec::new(),
            created_at: now,
            updated_at: now,
            access_count: 0,
            source: None,
            trust: TrustLevel::default(),
            strength: 1,
            active: true,
            superseded_by: None,
            reinforcements: Vec::new(),
            embedding: None,
            embedding_model: None,
            confidence: 1.0,
            provenance: None,
            lifecycle: LifecycleMetadata::active(),
            review: MemoryReviewState::default(),
            critical: false,
            identity: IdentityMetadata::empty(),
            subject_key: None,
            artifact: None,
            metrics: MemoryMetrics::default(),
            properties: BTreeMap::new(),
        }
    }

    /// Attach a typed property, replacing any existing value for `key`.
    pub fn with_property(
        mut self,
        key: impl Into<String>,
        value: impl Into<serde_json::Value>,
    ) -> Self {
        self.properties.insert(key.into(), value.into());
        self
    }

    /// Read a typed property by key.
    pub fn property(&self, key: &str) -> Option<&serde_json::Value> {
        self.properties.get(key)
    }

    /// Attach or replace artifact metadata (link nodes only).
    pub fn with_artifact(mut self, artifact: ArtifactMetadata) -> Self {
        self.artifact = Some(artifact);
        self
    }

    pub fn refresh_search_text(&mut self) {
        self.search_text = normalize_memory_search_text(&self.content, &self.tags);
    }

    pub fn searchable_text(&self) -> std::borrow::Cow<'_, str> {
        if self.search_text.is_empty() {
            std::borrow::Cow::Owned(normalize_memory_search_text(&self.content, &self.tags))
        } else {
            std::borrow::Cow::Borrowed(&self.search_text)
        }
    }

    /// Get effective confidence after time-based decay
    /// Half-life varies by category:
    /// - Correction: 365 days (user corrections are high value)
    /// - Preference: 90 days (preferences may evolve)
    /// - Fact: 30 days (codebase facts can become stale)
    /// - Entity: 60 days (entities change moderately)
    pub fn effective_confidence(&self) -> f32 {
        let age_days = (Utc::now() - self.created_at).num_days() as f32;
        let half_life = match self.category {
            MemoryCategory::Correction => 365.0,
            MemoryCategory::Preference => 90.0,
            MemoryCategory::Fact => 30.0,
            MemoryCategory::Entity => 60.0,
            // v2 decay policies live in the ontology; these are the same
            // values inlined so confidence math stays available without it.
            MemoryCategory::EnvFact => 30.0,
            MemoryCategory::Contract => 180.0,
            MemoryCategory::ProcessRule => 120.0,
            MemoryCategory::Observation => 45.0,
            MemoryCategory::Custom(_) => 45.0, // Default for custom categories
        };

        // Exponential decay: confidence * e^(-age/half_life * ln(2))
        // Also boost slightly for access count
        let decay = (-age_days / half_life * 0.693).exp();
        let access_boost = 1.0 + 0.1 * (self.access_count as f32 + 1.0).ln();

        (self.confidence * decay * access_boost).min(1.0)
    }

    /// Boost confidence (called when memory was useful)
    pub fn boost_confidence(&mut self, amount: f32) {
        self.confidence = (self.confidence + amount).min(1.0);
        self.access_count += 1;
        self.updated_at = Utc::now();
    }

    /// Decay confidence (called when memory was retrieved but not relevant)
    pub fn decay_confidence(&mut self, amount: f32) {
        self.confidence = (self.confidence - amount).max(0.0);
    }

    pub fn with_provenance(mut self, provenance: ProvenanceRecord) -> Self {
        self.provenance = Some(provenance);
        self
    }

    pub fn with_source_provenance(
        mut self,
        source: impl Into<String>,
        method: ExtractionMethod,
    ) -> Self {
        self.provenance = Some(ProvenanceRecord::new(source, method));
        self
    }

    /// Effective provenance for validation and conflict resolution.
    /// Missing provenance is treated as the mem-plugin default heuristic
    /// (`method=user_stated`, `confidence=0.5`) so legacy data remains usable.
    pub fn effective_provenance(&self) -> Cow<'_, ProvenanceRecord> {
        match &self.provenance {
            Some(p) => Cow::Borrowed(p),
            None => Cow::Owned(ProvenanceRecord::default_heuristic()),
        }
    }

    pub fn with_lifecycle(mut self, lifecycle: LifecycleMetadata) -> Self {
        self.lifecycle = lifecycle;
        self
    }

    pub fn with_status(mut self, status: MemoryStatus) -> Self {
        self.lifecycle.status = status;
        self
    }

    pub fn with_critical(mut self, critical: bool) -> Self {
        self.critical = critical;
        self
    }

    pub fn with_review(mut self, review: MemoryReviewState) -> Self {
        self.review = review;
        self
    }

    pub fn with_needs_review(mut self) -> Self {
        self.review.needs_review = true;
        self
    }

    pub fn with_identity(mut self, identity: IdentityMetadata) -> Self {
        self.identity = identity;
        self
    }

    pub fn with_identity_key(mut self, key: impl Into<String>) -> Self {
        self.identity.keys.push(key.into());
        self
    }

    pub fn with_alias(mut self, alias: impl Into<String>) -> Self {
        self.identity.aliases.push(alias.into());
        self
    }

    /// Whether this memory is retrievable given its lifecycle status and effective window.
    pub fn is_retrievable_now(&self) -> bool {
        self.active && self.lifecycle.is_retrievable_now()
    }

    /// Whether this memory is a terminal / soft-deleted instance.
    pub fn is_terminal(&self) -> bool {
        self.lifecycle.status.is_terminal()
    }

    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self.refresh_search_text();
        self
    }

    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self
    }

    pub fn with_trust(mut self, trust: TrustLevel) -> Self {
        self.trust = trust;
        self
    }

    /// Override the generated id (e.g. deterministic ids like `skill:<name>`).
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = id.into();
        self
    }

    /// Override created/updated timestamps (e.g. to backdate synthetic entries).
    pub fn with_timestamps(mut self, created_at: DateTime<Utc>, updated_at: DateTime<Utc>) -> Self {
        self.created_at = created_at;
        self.updated_at = updated_at;
        self
    }

    pub fn touch(&mut self) {
        self.updated_at = Utc::now();
        self.access_count += 1;
    }

    /// Record that this memory was selected by retrieval but not necessarily
    /// delivered. Deliberately leaves `updated_at` and `access_count` alone so
    /// a selection does not refresh TTL or invalidate publication snapshots.
    pub fn record_retrieval_candidate(&mut self) {
        self.metrics.retrieval_count = self.metrics.retrieval_count.saturating_add(1);
        self.metrics.last_retrieved_at = Some(Utc::now());
    }

    /// Record that this memory was actually injected into a model context.
    /// Injection is real use, so it also refreshes the legacy touch counter.
    pub fn record_injection(&mut self) {
        self.metrics.injection_count = self.metrics.injection_count.saturating_add(1);
        self.metrics.last_injected_at = Some(Utc::now());
        self.touch();
    }

    /// Attribute a downstream success or failure to this memory.
    pub fn record_outcome(&mut self, success: bool) {
        if success {
            self.metrics.outcome_successes = self.metrics.outcome_successes.saturating_add(1);
        } else {
            self.metrics.outcome_failures = self.metrics.outcome_failures.saturating_add(1);
        }
    }

    /// Reinforce this memory (called when same info is encountered again)
    pub fn reinforce(&mut self, session_id: &str, message_index: usize) {
        self.strength += 1;
        self.updated_at = Utc::now();
        self.reinforcements.push(Reinforcement {
            session_id: session_id.to_string(),
            message_index,
            timestamp: Utc::now(),
        });
    }

    /// Mark this memory as superseded by another
    pub fn supersede(&mut self, new_id: &str) {
        self.active = false;
        self.superseded_by = Some(new_id.to_string());
    }

    /// Set embedding vector
    pub fn with_embedding(mut self, embedding: Vec<f32>) -> Self {
        self.embedding = Some(embedding);
        self
    }

    /// Set embedding vector together with the model id that produced it.
    pub fn with_embedding_for_model(
        mut self,
        embedding: Vec<f32>,
        model: impl Into<String>,
    ) -> Self {
        self.embedding = Some(embedding);
        self.embedding_model = Some(model.into());
        self
    }

    /// Set or clear the embedding and its model id together, keeping the two
    /// fields consistent.
    pub fn set_embedding(&mut self, embedding: Option<Vec<f32>>, model: Option<String>) {
        self.embedding = embedding;
        self.embedding_model = model;
    }

    /// Check if this memory has an embedding
    pub fn has_embedding(&self) -> bool {
        self.embedding.is_some()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum MemoryCategory {
    Fact,
    Preference,
    Entity,
    Correction,
    /// v2 ontology types. Stored as first-class variants (not `Custom`) so
    /// enum matches see them; serialization stays lowercase strings, which
    /// round-trips both the variants and every string ever written as
    /// `Custom` (older graphs keep loading unchanged).
    EnvFact,
    Contract,
    ProcessRule,
    Observation,
    Custom(String),
}

impl std::fmt::Display for MemoryCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MemoryCategory::Fact => write!(f, "fact"),
            MemoryCategory::Preference => write!(f, "preference"),
            MemoryCategory::EnvFact => write!(f, "env_fact"),
            MemoryCategory::Contract => write!(f, "contract"),
            MemoryCategory::ProcessRule => write!(f, "process_rule"),
            MemoryCategory::Observation => write!(f, "observation"),
            MemoryCategory::Entity => write!(f, "entity"),
            MemoryCategory::Correction => write!(f, "correction"),
            MemoryCategory::Custom(s) => write!(f, "{}", s),
        }
    }
}

impl std::str::FromStr for MemoryCategory {
    type Err = std::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s.to_lowercase().as_str() {
            "fact" => MemoryCategory::Fact,
            "preference" => MemoryCategory::Preference,
            "entity" => MemoryCategory::Entity,
            "correction" => MemoryCategory::Correction,
            "env_fact" | "envfact" => MemoryCategory::EnvFact,
            "contract" => MemoryCategory::Contract,
            "process_rule" | "processrule" => MemoryCategory::ProcessRule,
            "observation" => MemoryCategory::Observation,
            other => MemoryCategory::Custom(other.to_string()),
        })
    }
}

impl MemoryCategory {
    /// Parse a category string from LLM extraction output.
    /// Maps legacy/incorrect category names to the correct variant and avoids
    /// blindly defaulting to Fact.
    pub fn from_extracted(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "fact" | "facts" => MemoryCategory::Fact,
            "preference" | "preferences" | "pref" => MemoryCategory::Preference,
            "correction" | "corrections" | "fix" | "bug" => MemoryCategory::Correction,
            "entity" | "entities" => MemoryCategory::Entity,
            "env_fact" | "envfact" | "environment" | "environment_fact" => MemoryCategory::EnvFact,
            "contract" | "contracts" | "api_contract" => MemoryCategory::Contract,
            "process_rule" | "processrule" | "rule" | "procedure" => MemoryCategory::ProcessRule,
            "observation" | "lesson" | "learning" => MemoryCategory::Observation,
            _ => MemoryCategory::Fact,
        }
    }
}

use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryScope {
    Project,
    Global,
    All,
}

impl MemoryScope {
    pub fn includes_project(self) -> bool {
        matches!(self, Self::Project | Self::All)
    }

    pub fn includes_global(self) -> bool {
        matches!(self, Self::Global | Self::All)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MemoryStore {
    pub entries: Vec<MemoryEntry>,
    #[serde(default)]
    pub metadata: HashMap<String, String>,
}

impl MemoryStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, entry: MemoryEntry) -> String {
        let id = entry.id.clone();
        self.entries.push(entry);
        id
    }

    pub fn by_category(&self, category: &MemoryCategory) -> Vec<&MemoryEntry> {
        self.entries
            .iter()
            .filter(|entry| &entry.category == category)
            .collect()
    }

    pub fn search(&self, query: &str) -> Vec<&MemoryEntry> {
        let query_lower = normalize_search_text(query);
        if query_lower.is_empty() {
            return Vec::new();
        }

        self.entries
            .iter()
            .filter(|entry| memory_matches_search(entry, &query_lower))
            .collect()
    }

    pub fn get(&self, id: &str) -> Option<&MemoryEntry> {
        self.entries.iter().find(|entry| entry.id == id)
    }

    pub fn remove(&mut self, id: &str) -> Option<MemoryEntry> {
        if let Some(pos) = self.entries.iter().position(|entry| entry.id == id) {
            Some(self.entries.remove(pos))
        } else {
            None
        }
    }

    pub fn get_relevant(&self, limit: usize) -> Vec<&MemoryEntry> {
        ranking::top_k_by_score(
            self.entries
                .iter()
                .filter(|entry| entry.is_retrievable_now())
                .map(|entry| (entry, memory_score(entry) as f32)),
            limit,
        )
        .into_iter()
        .map(|(entry, _)| entry)
        .collect()
    }

    pub fn format_for_prompt(&self, limit: usize) -> Option<String> {
        let relevant: Vec<MemoryEntry> = self.get_relevant(limit).into_iter().cloned().collect();
        format_entries_for_prompt(&relevant, limit)
    }
}

pub fn memory_score(entry: &MemoryEntry) -> f64 {
    if !entry.is_retrievable_now() {
        return 0.0;
    }

    let mut score = 0.0;
    let age_hours = (Utc::now() - entry.updated_at).num_hours() as f64;
    score += 100.0 / (1.0 + age_hours / 24.0);
    score += (entry.access_count as f64).sqrt() * 10.0;
    score += match entry.category {
        MemoryCategory::Correction => 50.0,
        MemoryCategory::Preference => 30.0,
        MemoryCategory::Fact => 20.0,
        MemoryCategory::Entity => 10.0,
        MemoryCategory::Contract => 25.0,
        MemoryCategory::ProcessRule => 40.0,
        MemoryCategory::EnvFact => 15.0,
        MemoryCategory::Observation => 5.0,
        MemoryCategory::Custom(_) => 5.0,
    };
    score *= match entry.trust {
        TrustLevel::High => 1.5,
        TrustLevel::Medium => 1.0,
        TrustLevel::Low => 0.7,
    };
    score += (entry.strength as f64).ln() * 5.0;
    score
}

fn selected_entries_for_prompt(entries: &[MemoryEntry], limit: usize) -> Vec<&MemoryEntry> {
    let mut selected = Vec::new();
    let mut seen_content = HashSet::new();

    for entry in entries.iter().filter(|entry| entry.is_retrievable_now()) {
        if selected.len() >= limit {
            break;
        }

        let dedupe_key = entry
            .content
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        if dedupe_key.is_empty() || !seen_content.insert(dedupe_key) {
            continue;
        }

        selected.push(entry);
    }

    selected
}

pub fn format_entries_for_prompt(entries: &[MemoryEntry], limit: usize) -> Option<String> {
    format_entries_for_prompt_with_header(entries, limit, false, false)
}

pub fn format_relevant_prompt(entries: &[MemoryEntry], limit: usize) -> Option<String> {
    format_entries_for_prompt(entries, limit).map(|formatted| format!("# Memory\n\n{formatted}"))
}

pub fn format_relevant_display_prompt(entries: &[MemoryEntry], limit: usize) -> Option<String> {
    format_entries_for_prompt_with_header(entries, limit, true, true)
}

fn format_entries_for_prompt_with_header(
    entries: &[MemoryEntry],
    limit: usize,
    include_header: bool,
    include_updated_at_comments: bool,
) -> Option<String> {
    let mut sections: HashMap<MemoryCategory, Vec<&MemoryEntry>> = HashMap::new();

    for entry in selected_entries_for_prompt(entries, limit) {
        sections
            .entry(entry.category.clone())
            .or_default()
            .push(entry);
    }

    if sections.is_empty() {
        return None;
    }

    let mut output = String::new();
    let order = [
        MemoryCategory::Correction,
        MemoryCategory::Fact,
        MemoryCategory::Preference,
        MemoryCategory::Entity,
    ];

    let mut write_section = |title: &str, items: Vec<&MemoryEntry>| {
        if !output.is_empty() {
            output.push('\n');
        }
        output.push_str(&format!("## {title}\n"));
        for (idx, item) in items.into_iter().enumerate() {
            let badge = if item.review.needs_review {
                " [needs review]"
            } else {
                ""
            };
            output.push_str(&format!("{}. {}{}\n", idx + 1, item.content.trim(), badge));
            if include_updated_at_comments {
                output.push_str(&format!(
                    "<!-- updated_at: {} -->\n",
                    item.updated_at.to_rfc3339()
                ));
            }
        }
    };

    for cat in &order {
        if let Some(items) = sections.remove(cat) {
            let title = match cat {
                MemoryCategory::Correction => "Corrections",
                MemoryCategory::Fact => "Facts",
                MemoryCategory::Preference => "Preferences",
                MemoryCategory::Entity => "Entities",
                MemoryCategory::EnvFact => "Environment Facts",
                MemoryCategory::Contract => "Contracts",
                MemoryCategory::ProcessRule => "Process Rules",
                MemoryCategory::Observation => "Observations",
                MemoryCategory::Custom(_) => "Custom",
            };
            write_section(title, items);
        }
    }

    let mut custom_sections: BTreeMap<String, Vec<&MemoryEntry>> = BTreeMap::new();
    for (cat, items) in sections {
        match cat {
            MemoryCategory::Custom(name) => {
                custom_sections.insert(name, items);
            }
            other => {
                custom_sections.insert(other.to_string(), items);
            }
        }
    }
    for (name, items) in custom_sections {
        write_section(&name, items);
    }

    if output.is_empty() {
        None
    } else if include_header {
        Some(format!("# Memory\n\n{}", output.trim()))
    } else {
        Some(output.trim().to_string())
    }
}

pub fn normalize_search_text(text: &str) -> String {
    let mut normalized = String::with_capacity(text.len());
    append_normalized_search_text(&mut normalized, text);
    normalized
}

/// Append a normalized component, separating nonempty components with one space.
/// Keep whole-string Unicode lowercasing for contextual mappings (Greek sigma).
fn append_normalized_search_text(normalized: &mut String, text: &str) {
    let mut pending_space = !normalized.is_empty();
    if text.is_ascii() {
        for byte in text.bytes() {
            if byte.is_ascii_whitespace()
                || matches!(byte, b'\x0b' | b'-' | b'_' | b'/' | b'\\' | b'.' | b':')
            {
                pending_space = !normalized.is_empty();
            } else {
                if pending_space {
                    normalized.push(' ');
                    pending_space = false;
                }
                normalized.push(byte.to_ascii_lowercase() as char);
            }
        }
        return;
    }

    let lowered = text.trim().to_lowercase();
    for ch in lowered.chars() {
        if ch.is_whitespace() || matches!(ch, '-' | '_' | '/' | '\\' | '.' | ':') {
            pending_space = !normalized.is_empty();
        } else {
            if pending_space {
                normalized.push(' ');
                pending_space = false;
            }
            normalized.push(ch);
        }
    }
}

pub fn is_skill_memory(entry: &MemoryEntry) -> bool {
    entry.id.starts_with("skill:")
        || entry.source.as_deref() == Some("skill_registry")
        || matches!(
            &entry.category,
            MemoryCategory::Custom(name) if name.eq_ignore_ascii_case("Skills")
        )
}

/// Whether `entry` is a link node: an external artifact (goal, skill) mirrored
/// into the memory graph under a reserved id prefix rather than an extractable
/// memory instance.
///
/// Link nodes are written by the owning subsystem, carry a bounded pointer body
/// and are exempt from TTL collection (the artifact has its own lifecycle; the
/// graph only indexes it).
pub fn is_link_node(entry: &MemoryEntry) -> bool {
    crate::ontology::is_link_id(&entry.id)
}

pub fn collect_skill_query_terms(query_text: &str) -> HashSet<String> {
    const STOPWORDS: &[&str] = &[
        "about", "after", "before", "could", "from", "have", "just", "make", "ready", "should",
        "start", "that", "their", "there", "they", "this", "what", "when", "where", "which",
        "while", "will", "with", "work", "would", "your",
    ];

    let normalized = normalize_search_text(query_text);
    normalized
        .split_whitespace()
        .filter(|term| term.len() >= 4)
        .filter(|term| !STOPWORDS.contains(term))
        .map(str::to_string)
        .collect()
}

pub fn skill_retrieval_bonus(entry: &MemoryEntry, query_terms: &HashSet<String>) -> f32 {
    if !is_skill_memory(entry) || query_terms.is_empty() {
        return 0.0;
    }

    let searchable = entry.searchable_text();
    let overlap = query_terms
        .iter()
        .filter(|term| searchable.contains(term.as_str()))
        .count();

    match overlap {
        0 | 1 => 0.0,
        2 => 0.08,
        3 => 0.14,
        _ => 0.20,
    }
}

pub fn normalize_memory_search_text(content: &str, tags: &[String]) -> String {
    let capacity = tags.iter().fold(content.len(), |len, tag| {
        len.saturating_add(tag.len()).saturating_add(1)
    });
    let mut normalized = String::with_capacity(capacity);
    append_normalized_search_text(&mut normalized, content);
    for tag in tags {
        append_normalized_search_text(&mut normalized, tag);
    }
    normalized
}

pub fn memory_matches_search(memory: &MemoryEntry, normalized_query: &str) -> bool {
    memory.searchable_text().contains(normalized_query)
}

pub mod ranking {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    struct TopKItem<T> {
        score: f32,
        ordinal: usize,
        value: T,
    }

    impl<T> PartialEq for TopKItem<T> {
        fn eq(&self, other: &Self) -> bool {
            self.score.to_bits() == other.score.to_bits() && self.ordinal == other.ordinal
        }
    }

    impl<T> Eq for TopKItem<T> {}

    impl<T> PartialOrd for TopKItem<T> {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    impl<T> Ord for TopKItem<T> {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.score
                .total_cmp(&other.score)
                .then_with(|| self.ordinal.cmp(&other.ordinal))
        }
    }

    pub fn top_k_by_score<T, I>(items: I, limit: usize) -> Vec<(T, f32)>
    where
        I: IntoIterator<Item = (T, f32)>,
    {
        if limit == 0 {
            return Vec::new();
        }

        let mut heap: BinaryHeap<Reverse<TopKItem<T>>> = BinaryHeap::new();

        for (ordinal, (value, score)) in items.into_iter().enumerate() {
            let candidate = Reverse(TopKItem {
                score,
                ordinal,
                value,
            });

            if heap.len() < limit {
                heap.push(candidate);
                continue;
            }

            let replace = heap
                .peek()
                .map(|smallest| score > smallest.0.score)
                .unwrap_or(false);
            if replace {
                heap.pop();
                heap.push(candidate);
            }
        }

        let mut results: Vec<_> = heap
            .into_iter()
            .map(|Reverse(item)| (item.value, item.score, item.ordinal))
            .collect();
        results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
        results
            .into_iter()
            .map(|(value, score, _)| (value, score))
            .collect()
    }

    #[derive(Debug)]
    struct TopKOrdItem<T, K> {
        key: K,
        ordinal: usize,
        value: T,
    }

    impl<T, K: Ord> PartialEq for TopKOrdItem<T, K> {
        fn eq(&self, other: &Self) -> bool {
            self.key == other.key && self.ordinal == other.ordinal
        }
    }

    impl<T, K: Ord> Eq for TopKOrdItem<T, K> {}

    impl<T, K: Ord> PartialOrd for TopKOrdItem<T, K> {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    impl<T, K: Ord> Ord for TopKOrdItem<T, K> {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.key
                .cmp(&other.key)
                .then_with(|| self.ordinal.cmp(&other.ordinal))
        }
    }

    pub fn top_k_by_ord<T, K, I>(items: I, limit: usize) -> Vec<(T, K)>
    where
        I: IntoIterator<Item = (T, K)>,
        K: Ord,
    {
        if limit == 0 {
            return Vec::new();
        }

        let mut heap: BinaryHeap<Reverse<TopKOrdItem<T, K>>> = BinaryHeap::new();

        for (ordinal, (value, key)) in items.into_iter().enumerate() {
            let candidate = Reverse(TopKOrdItem {
                key,
                ordinal,
                value,
            });

            if heap.len() < limit {
                heap.push(candidate);
                continue;
            }

            let replace = heap
                .peek()
                .map(|smallest| candidate.0.key > smallest.0.key)
                .unwrap_or(false);
            if replace {
                heap.pop();
                heap.push(candidate);
            }
        }

        let mut results: Vec<_> = heap
            .into_iter()
            .map(|Reverse(item)| (item.value, item.key, item.ordinal))
            .collect();
        results.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
        results
            .into_iter()
            .map(|(value, key, _)| (value, key))
            .collect()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn top_k_by_score_keeps_highest_scores_in_order() {
            let ranked = top_k_by_score([("a", 1.0), ("b", 3.0), ("c", 2.0)], 2);
            assert_eq!(ranked, vec![("b", 3.0), ("c", 2.0)]);
        }

        #[test]
        fn top_k_by_ord_keeps_highest_keys_in_order() {
            let ranked = top_k_by_ord([("a", 1), ("b", 3), ("c", 2)], 2);
            assert_eq!(ranked, vec![("b", 3), ("c", 2)]);
        }

        #[test]
        fn top_k_zero_limit_is_empty() {
            assert!(top_k_by_score([("a", 1.0)], 0).is_empty());
            assert!(top_k_by_ord([("a", 1)], 0).is_empty());
        }

        #[test]
        fn entry_properties_round_trip_and_keep_default_empty() {
            use crate::{MemoryCategory, MemoryEntry};

            let entry = MemoryEntry::new(MemoryCategory::Fact, "typed metadata")
                .with_property("subject", "api:/task")
                .with_property("weight", 33);
            assert_eq!(
                entry.property("subject"),
                Some(&serde_json::json!("api:/task"))
            );
            assert_eq!(entry.property("weight"), Some(&serde_json::json!(33)));

            let json = serde_json::to_value(&entry).expect("serialize entry");
            assert!(json.get("properties").is_some());
            let restored: MemoryEntry = serde_json::from_value(json).expect("deserialize entry");
            assert_eq!(restored.properties, entry.properties);

            let plain = MemoryEntry::new(MemoryCategory::Fact, "plain");
            let json = serde_json::to_value(&plain).expect("serialize plain");
            assert!(
                json.get("properties").is_none(),
                "empty properties should stay out of stored JSON"
            );
            let restored: MemoryEntry =
                serde_json::from_value(json).expect("legacy entry without properties");
            assert!(restored.properties.is_empty());
        }

        #[test]
        fn retrieval_uses_lifecycle_status_not_only_active_flag() {
            use crate::{
                LifecycleMetadata, MemoryCategory, MemoryEntry, MemoryStore, memory_score,
            };

            let mut store = MemoryStore::new();
            let active = store.add(MemoryEntry::new(MemoryCategory::Fact, "active memory"));
            store.add(
                MemoryEntry::new(MemoryCategory::Fact, "expired memory")
                    .with_lifecycle(LifecycleMetadata::expired()),
            );
            store.add(
                MemoryEntry::new(MemoryCategory::Fact, "deprecated memory")
                    .with_lifecycle(LifecycleMetadata::deprecated("old")),
            );
            store.add(
                MemoryEntry::new(MemoryCategory::Fact, "future memory").with_lifecycle(
                    LifecycleMetadata::active()
                        .with_effective_from(chrono::Utc::now() + chrono::Duration::days(1)),
                ),
            );
            let superseded = store.add(MemoryEntry::new(MemoryCategory::Fact, "superseded memory"));
            store.entries.iter_mut().for_each(|entry| {
                if entry.id == superseded {
                    entry.active = false;
                    entry.superseded_by = Some(active.clone());
                }
            });

            let relevant = store.get_relevant(10);
            assert_eq!(relevant.len(), 1);
            assert_eq!(relevant[0].id, active);
            assert!(store.format_for_prompt(10).is_some());
            for memory in &store.entries {
                if memory.id != active {
                    assert_eq!(memory_score(memory), 0.0, "{}", memory.id);
                }
            }
        }
    }
}
