from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Ingestion Service"
    app_host: str = "0.0.0.0"
    app_port: int = 9070

    text_llm_provider: str = "botengine"
    ocr_provider: str = "botengine"

    botengine_base_url: str = "http://botengine.amerandish.ir/v1"
    botengine_api_key: str
    botengine_timeout_seconds: int = 300

    llm_model: str = "Qwen3-Next-80B-A3B-Instruct"
    ocr_model: str = "Qwen3-VL-235B-A22B-Instruct"

    local_llm_base_url: str = "http://192.168.88.9:11436"
    local_llm_api_key: str | None = None
    local_llm_model: str = "gemma-4-31B-it-int4-AutoRound"
    local_llm_timeout_seconds: int = 300

    local_ocr_base_url: str = "http://192.168.88.9:11436"
    local_ocr_api_key: str | None = None
    local_ocr_model: str = "gemma-4-31B-it-int4-AutoRound"
    local_ocr_timeout_seconds: int = 600

    asr_service_base_url: str = "http://192.168.88.9:8040"
    asr_process_endpoint: str = "/process-audio/"
    asr_timeout_seconds: int = 1800

    embedding_base_url: str = "http://192.168.88.9:11434/v1"
    embedding_endpoint: str = "/embeddings"
    embedding_model: str = "qwen3-embedding:8b"
    embedding_timeout_seconds: int = 120

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "knowledge_chunks_qwen3_embedding_8b_v1"
    qdrant_distance: str = "Cosine"

    pdf_ocr_dpi: int = 300
    pdf_chunk_pages: int = 8

    ocr_page_max_retries: int = 5
    ocr_page_retry_backoff_seconds: int = 15
    ocr_page_retry_backoff_multiplier: int = 2

    max_llm_input_chars: int = 55000
    target_chunk_chars: int = 2000
    min_chunk_chars: int = 600
    overlap_chars: int = 160
    chunking_max_retries: int = 3
    language: str = "fa"

    hybrid_chunking_enabled: bool = True
    hybrid_line_window_size: int = 120
    hybrid_line_window_overlap: int = 15
    hybrid_header_footer_top_lines: int = 3
    hybrid_header_footer_bottom_lines: int = 3
    hybrid_header_footer_min_pages: int = 3
    hybrid_header_footer_min_ratio: float = 0.30

    hybrid_min_chunk_chars: int = 900
    hybrid_target_chunk_chars: int = 2600
    hybrid_max_chunk_chars: int = 4200
    hybrid_hard_max_chunk_chars: int = 6200
    hybrid_overlap_chars: int = 220

    hybrid_embedding_boundary_enabled: bool = True
    hybrid_boundary_window_units: int = 3
    hybrid_embedding_batch_size: int = 16

    hybrid_layout_llm_enabled: bool = True
    hybrid_metadata_llm_enabled: bool = True
    hybrid_metadata_max_input_chars: int = 6000
    hybrid_metadata_max_chunks: int = 500
    hybrid_llm_max_retries: int = 3

    # Per-agent LLM routing for A/B tests.
    # None means: use TEXT_LLM_PROVIDER and its default model.
    hybrid_layout_llm_provider: str | None = None
    hybrid_layout_llm_model: str | None = None
    hybrid_metadata_llm_provider: str | None = None
    hybrid_metadata_llm_model: str | None = None

    hybrid_relations_enabled: bool = True
    hybrid_context_sibling_window: int = 1
    hybrid_context_parent_summary_max_chars: int = 1200
    hybrid_context_unit_max_children: int = 200

    hybrid_cleanup_noise_markers_enabled: bool = True
    hybrid_overlap_only_for_dependencies: bool = True
    hybrid_clean_section_path_enabled: bool = True
    hybrid_clean_section_path_max_items: int = 3
    hybrid_clean_section_path_max_item_chars: int = 140

    # v3 step1.2 relation quality.
    # Soft scoring, not hard boundary/dependency rules.
    hybrid_dependency_confidence_threshold: float = 0.50
    hybrid_dependency_same_parent_weight: float = 0.22
    hybrid_dependency_same_section_weight: float = 0.18
    hybrid_dependency_continuation_weight: float = 0.34
    hybrid_dependency_previous_open_weight: float = 0.16
    hybrid_dependency_overlap_weight: float = 0.10
    hybrid_dependency_heading_penalty: float = 0.18
    hybrid_dependency_store_debug: bool = True

    hybrid_prefer_chunk_start_headings_for_section_path: bool = True
    hybrid_section_path_start_scan_lines: int = 8

    batch_size: int = 16

    # Section tree agent
    # Builds document-level clean section paths from a compressed chunk manifest.
    hybrid_section_tree_enabled: bool = True
    hybrid_section_tree_llm_provider: str | None = None
    hybrid_section_tree_llm_model: str | None = None
    hybrid_section_tree_max_text_start_chars: int = 900
    hybrid_section_tree_max_text_end_chars: int = 350
    hybrid_section_tree_max_raw_path_items: int = 6
    hybrid_section_tree_max_section_path_items: int = 4
    hybrid_section_tree_max_item_chars: int = 160



    # Hybrid chunking architecture selector
    # v2 = legacy flow, v4 = atomic outline parent-aware flow
    hybrid_chunking_architecture: str = "v4"

    # v4 outline manifest / timeline settings
    hybrid_v4_outline_llm_enabled: bool = True
    hybrid_v4_outline_llm_max_retries: int = 3
    hybrid_v4_outline_retry_base_delay_seconds: float = 3.0
    hybrid_v4_outline_context_before_units: int = 2
    hybrid_v4_outline_context_after_units: int = 6
    hybrid_v4_outline_manifest_max_units: int = 1200
    hybrid_v4_outline_min_evidence_for_ratio_gate: int = 3
    hybrid_v4_outline_min_llm_item_ratio: float = 0.50
    hybrid_v4_outline_min_derived_item_ratio: float = 0.10
    hybrid_v4_outline_min_strong_derived_for_gate: int = 3
    hybrid_v4_outline_min_strong_derived_item_ratio: float = 0.35

    # Large-manifest windowed outline timeline agent
    hybrid_v4_outline_window_enabled: bool = True
    hybrid_v4_outline_window_threshold_units: int = 220
    hybrid_v4_outline_window_unit_limit: int = 140
    hybrid_v4_outline_window_overlap_units: int = 12

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
