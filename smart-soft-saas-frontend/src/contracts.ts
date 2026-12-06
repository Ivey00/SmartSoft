export type TaskId = 'co' | 'nox' | 'so2' | 'o3' | 'co2' | 'co2_esp32';
export type ModelId = 'linear' | 'cnn' | 'lstm' | 'mlp';
export type Row = Record<string, string | number | null | boolean>;
export interface SensorReading { timestamp: string; value: number | null }
export interface Dataset {
  pollutant_id: string; profile: string | null; profile_label: string | null;
  id: TaskId; label: string; source: string; target: string; unit: string; rows: number;
  features: string[]; stations: string[]; station: string | null; start: string; end: string;
  latest: number | null; latest_timestamp: string; last_valid_timestamp: string | null;
  missing_target_pct: number; trend: SensorReading[];
}
export interface EvaluationMetrics {
  status: string; metrics: Record<string, number | null>; total_samples: number;
  valid_pairs: number; valid_pair_coverage: number; target_unit: string;
  sample_alignment_sha256: string | null; actual_values_sha256: string | null;
  normalization: { method: string; denominator: number | null };
}
export interface ModelRun {
  run_id: string; model_id: string; dataset_id: TaskId; created_at: string; status: string;
  smoke: boolean; inference_available: boolean; metrics: Record<string, EvaluationMetrics>;
  feature_names: string[]; target_name: string; target_unit: string; window_size: number;
  prediction_horizon: number; objective: string; artifact_paths: Record<string, string>;
  model_hyperparameters: Record<string, unknown>; training_configuration: Record<string, unknown>;
  preprocessing_configuration: Record<string, unknown>; scaling_configuration: Record<string, unknown>;
  comparison_groups: Record<string, string | null>; inference_unavailable_reason: string | null;
  split_boundaries: Record<string, unknown>; git: { commit: string; dirty: boolean };
}
export interface DeviceConnectivity {
  status: 'PENDING' | 'CONNECTED' | 'DISCONNECTED'; devices: EdgeDevice[];
  broker: string | null; topics: string[];
}
export interface EdgeDevice { id: string; name: string; state: 'CONNECTED' | 'DISCONNECTED'; last_message: string | null; topics: string[] }
export interface Alert { id: string; level: 'info' | 'warning' | 'critical'; message: string; source: 'dataset' | 'model' | 'hardware'; timestamp: string | null }
export interface Catalog {
  environment?:'development'|'production';
  capabilities?:{local_hardware:boolean;recorded_replay:boolean;model_inference:boolean};
  co2_summary?: { profiles: Record<string, { selected_by_validation: { model_id:string; validation:EvaluationMetrics;test:EvaluationMetrics }; baselines: { metrics:Record<string, Record<string, EvaluationMetrics>> } }> } | null;
  version: string; mode: string; python: string; source_count: number; datasets: Dataset[];
  runs: ModelRun[]; models: ModelInfo[];
  warnings: { path:string; message:string }[];
  hardware: DeviceConnectivity;
}
export interface ModelInfo {
  id: ModelId; label: string; trained_tasks: TaskId[]; evaluated_tasks: TaskId[]; inference_tasks: TaskId[];
  implementation_available: boolean; directory: string; inference_class: string;
  input_layout: string; training_history_supported: boolean;
}
export interface ModelInformation {
  model_id:ModelId; label:string; readme:string|null; required_local_results:string;
  required_artifacts:string[]; provisioning:string; input_layout:string; inference_class:string;
}
export interface ComparisonData { dataset_id:TaskId; partition:string; station:string|null; samples:number; series:Row[]; runs:{run_id:string;model_id:ModelId;metrics:EvaluationMetrics}[] }
export interface Exploration {
  dataset_id: TaskId; station: string | null; total: number; offset: number; columns: string[];
  rows: Row[]; series: Row[]; series_note: string; unit: string;
  missing: { feature: string; count: number; percentage: number | null }[];
  statistics: Record<string, Record<string, number | null>>;
  histogram: { counts: number[]; edges: number[] };
  correlation: { columns: string[]; values: (number | null)[][] };
}
export interface MissingFeature { feature: string; missing_before: number; missing_after: number; missing_before_pct: number; missing_after_pct: number; repaired_cells: number }
export interface QualityReview {
  figures: string[];
  rows: number; station_count: number | null; target: string; missing_values: MissingFeature[];
  methods: Record<string, { flagged_rows: number; flagged_rows_pct: number; scored_rows: number; scope: string }>;
  anomaly_feature_counts: Record<string, Record<string, number>>;
  cleaning: { missing_target_count: number; temporal_gaps: {count: number} };
  rolling_mad_diagnostics: unknown; rain_influence: unknown; missing_run_summaries: unknown;
  overlap_common_post_reference_scope: unknown; rolling_attribution: unknown;
  constant_feature_descriptors: unknown;
}
export interface Quality { review: QualityReview | null; features: Record<string, unknown> | null; sequences: Record<string, unknown> | null }
export interface RunDetail { manifest: ModelRun; history: Row[]; predictions: Row[]; filtered_samples: number; residual_histogram: {counts:number[];edges:number[]}; scatter:number[][] }
export interface Prediction {
  run_id: string; timestamp: string; station: string | null; estimated_concentration: number | null;
  prediction_available: boolean; actual: number | null; target_unit: string;
  input_validation_status: string; execution_ms: number; window_size: number; horizon: number;
  input_source: string;
  model_id: ModelId; estimate_nonnegative: boolean | null; reason:string|null;
  limitations:string[]; diagnostic_only:boolean; fallback_enabled:boolean;
}
