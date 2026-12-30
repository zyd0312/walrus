// Copyright (c) Walrus Foundation
// SPDX-License-Identifier: Apache-2.0

//! Lightweight, opt-in JSONL tracing for Phase 2A-1 recovery path and component measurements.
//!
//! When inactive (the default in production and ordinary unit tests), every emission site pays
//! only a single relaxed atomic load.

use std::{
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
    path::Path,
    sync::{
        Mutex,
        OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use serde::Serialize;

static TRACE_ENABLED: AtomicBool = AtomicBool::new(false);
static TRACE_START: OnceLock<Instant> = OnceLock::new();
static TRACE_WRITER: OnceLock<Mutex<Option<BufWriter<File>>>> = OnceLock::new();

/// A single structured recovery trace record written as one JSONL line.
#[derive(Debug, Serialize)]
pub(crate) struct TraceEnvelope<'a, T: Serialize> {
    /// Monotonic timestamp in microseconds relative to trace start.
    pub ts_us: u64,
    /// Optional storage node identifier (short public key or label).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node_id: Option<&'a str>,
    /// Optional epoch associated with the event.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub epoch: Option<u32>,
    /// Optional blob identifier (display string).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blob_id: Option<String>,
    /// Optional shard index associated with the event.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shard_index: Option<u16>,
    /// Event payload.
    #[serde(flatten)]
    pub event: T,
}

/// Returns whether recovery tracing is currently enabled.
#[inline]
pub(crate) fn is_enabled() -> bool {
    TRACE_ENABLED.load(Ordering::Relaxed)
}

/// Returns monotonic microseconds since trace initialization (or 0 if uninitialized).
#[inline]
pub(crate) fn now_us() -> u64 {
    TRACE_START
        .get()
        .map(|start| start.elapsed().as_micros() as u64)
        .unwrap_or(0)
}

/// Starts (or switches) the active JSONL trace file and enables event recording.
///
/// Only compiled for tests or explicit instrumentation harnesses.
#[cfg(any(test, feature = "test-utils"))]
pub(crate) fn enable_trace_file(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)?;
    let _ = TRACE_START.get_or_init(Instant::now);
    let slot = TRACE_WRITER.get_or_init(|| Mutex::new(None));
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(BufWriter::new(file));
    TRACE_ENABLED.store(true, Ordering::Release);
    Ok(())
}

/// Registers the `walrus-storage-node-client` timing hook to forward into recovery tracing.
#[cfg(any(test, feature = "test-utils"))]
pub(crate) fn install_client_timing_hook() {
    let _ = walrus_storage_node_client::set_symbol_timing_hook(
        |blob_id, target_index, target_type, timed| {
            emit(
                None,
                None,
                Some(blob_id.to_string()),
                None,
                RecoveryTraceEvent::SymbolClientFetchVerify {
                    target_type: if target_type.is_primary() {
                        "primary"
                    } else {
                        "secondary"
                    },
                    target_index: target_index.get(),
                    rpc_fetch_us: timed.rpc_fetch_us,
                    verify_symbols_us: timed.verify_symbols_us,
                    returned_count: timed.returned_count,
                    verified_count: timed.symbols.len(),
                    failed_verify_count: timed.failed_verify_count,
                    returned_symbol_ids_order: timed.returned_symbol_ids_order.clone(),
                    returned_bytes_est: timed.returned_bytes_est,
                },
            );
        },
    );
}

/// Flushes and disables the active trace file.
#[cfg(any(test, feature = "test-utils"))]
pub(crate) fn flush_and_disable() {
    TRACE_ENABLED.store(false, Ordering::Release);
    if let Some(slot) = TRACE_WRITER.get() {
        let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(writer) = guard.as_mut() {
            let _ = writer.flush();
        }
        *guard = None;
    }
}

/// Writes one JSONL event if tracing is enabled.
pub(crate) fn emit<T: Serialize>(
    node_id: Option<&str>,
    epoch: Option<u32>,
    blob_id: Option<String>,
    shard_index: Option<u16>,
    event: T,
) {
    if !is_enabled() {
        return;
    }
    let Some(slot) = TRACE_WRITER.get() else {
        return;
    };
    let env = TraceEnvelope {
        ts_us: now_us(),
        node_id,
        epoch,
        blob_id,
        shard_index,
        event,
    };
    if let Ok(line) = serde_json::to_string(&env) {
        let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(writer) = guard.as_mut() {
            let _ = writeln!(writer, "{line}");
        }
    }
}

/// Metadata describing one candidate helper node in `RemainingShards` order.
#[derive(Debug, Serialize)]
pub(crate) struct CandidateNodeInfo {
    /// Position in the B0 `RemainingShards` weighted-random queue.
    pub rank: usize,
    /// Committee member index.
    pub node_index: usize,
    /// Shard indices held by this candidate node.
    pub shard_ids: Vec<u16>,
    /// Orthogonal source sliver indices corresponding to those shards.
    pub source_sliver_indices: Vec<u16>,
    /// Number of original (systematic) source symbols held by this candidate.
    pub n_orig: usize,
    /// Number of parity source symbols held by this candidate.
    pub n_parity: usize,
}

/// Strongly-typed recovery trace events covering all four component points and both entry paths.
#[derive(Debug, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub(crate) enum RecoveryTraceEvent {
    /// Phase 2A-2: receiver task start event used to correlate targets to receivers.
    ReceiverTaskStart {
        receiver_id: String,
        target_pair_index: u16,
        target_sliver_index: u16,
        axis: &'static str,
        enqueue_order: &'static str,
    },
    /// Phase 2A-2: exact B0 candidate queue order emitted at `CollectRecoverySymbols::new`.
    RecoveryCandidateOrder {
        target_type: &'static str,
        target_index: u16,
        n_symbols_required: usize,
        candidates: Vec<CandidateNodeInfo>,
    },
    /// Phase 2A-2 v2: full network, fault-model, and deterministic per-node RTT profile for a run.
    RunNetworkProfile {
        run_id: String,
        harness_scope: &'static str,
        fault_model: &'static str,
        rtt_mechanism: &'static str,
        n_shards: u16,
        n_nodes: usize,
        seed: u64,
        rtt_target_ms: u64,
        missing_pairs: Vec<u16>,
        node_rtt_ms: Vec<f64>,
    },
    /// Helper-side `RecoverySymbolService` completed a single request.
    HelperSymbolServed {
        source_axis: &'static str,
        source_sliver_index: u16,
        target_pair_index: u16,
        target_sliver_index: u16,
        is_source_target: bool,
        request_origin: &'static str,
        receiver_id: Option<String>,
        arrival_ts_us: u64,
        exec_start_ts_us: u64,
        finish_ts_us: u64,
        queue_wait_us: u64,
        exec_us: u64,
        encode_calls: u8,
        merkle_build_calls: u8,
        cache_state: &'static str,
        encode_us: u64,
        merkle_build_us: u64,
        proof_extract_us: u64,
        symbol_bytes: usize,
        proof_bytes: usize,
        status: &'static str,
    },
    /// RocksDB sliver read completed.
    SliverDbRead {
        sliver_type: &'static str,
        duration_us: u64,
        value_bytes: usize,
        found: bool,
    },
    /// RocksDB sliver write completed.
    SliverDbWrite {
        sliver_type: &'static str,
        duration_us: u64,
        value_bytes: usize,
        ok: bool,
    },
    /// `RecoverSliver::recover` began attempting to collect symbols.
    RecoverSliverStart {
        target_type: &'static str,
        target_index: u16,
        n_symbols_required: usize,
        n_symbols_to_request: usize,
        additional_symbols: usize,
    },
    /// `CollectRecoverySymbols` dispatched one node batch request.
    SymbolRequestSent {
        target_type: &'static str,
        target_index: u16,
        request_rank: usize,
        node_index: usize,
        node_pk_short: String,
        shard_ids: Vec<u16>,
        source_sliver_indices: Vec<u16>,
        n_orig_requested: usize,
        is_target_source_on_helper: bool,
        requested_count: usize,
        send_ts_us: u64,
        backoff_num: u64,
        in_flight_symbols: usize,
    },
    /// One `ListVerifiedRecoverySymbols` request finished (ok, error, or timeout).
    SymbolRequestComplete {
        target_type: &'static str,
        target_index: u16,
        request_rank: usize,
        node_index: usize,
        requested_count: usize,
        returned_count: usize,
        returned_orig_count: usize,
        returned_source_indices: Vec<u16>,
        is_reissue: bool,
        status: &'static str,
        send_ts_us: u64,
        recv_ts_us: u64,
        rpc_fetch_us: u64,
        verify_symbols_us: u64,
        elapsed_us: u64,
        failed_verify_count: usize,
        returned_symbol_ids_order: Vec<String>,
        returned_bytes_est: usize,
        in_flight_symbols_after: usize,
    },
    /// Split client-side fetch vs per-symbol Merkle verification timing from HTTP client.
    SymbolClientFetchVerify {
        target_type: &'static str,
        target_index: u16,
        rpc_fetch_us: u64,
        verify_symbols_us: u64,
        returned_count: usize,
        verified_count: usize,
        failed_verify_count: usize,
        returned_symbol_ids_order: Vec<String>,
        returned_bytes_est: usize,
    },
    /// Remaining pending requests were cancelled after reaching `n_symbols_required`.
    SymbolRequestsCancelled {
        target_type: &'static str,
        target_index: u16,
        cancelled_request_count: usize,
        cancelled_in_flight_symbols: usize,
    },
    /// Symbol collection backed off before retrying.
    RecoveryBackoff {
        target_type: &'static str,
        target_index: u16,
        remaining_count: usize,
        backoff_num: u64,
    },
    /// `SymbolTracker` handed collected symbols to RS decoder + Merkle root check.
    SliverDecodeComplete {
        target_type: &'static str,
        target_index: u16,
        n_symbols_required: usize,
        select_ts_us: u64,
        collected_count: usize,
        collected_orig_count: usize,
        selected_count: usize,
        selected_orig_count: usize,
        missing_orig_count: usize,
        had_all_orig_available: bool,
        used_all_orig: bool,
        t_decode_us: u64,
        t_verify_root_us: u64,
        t_inconsistency_proof_us: u64,
        outcome: &'static str,
    },
    /// Path 1: whole-node recovery scan pass started.
    NodeRecoveryPassStart {
        pass_index: u64,
        target_epoch: u32,
    },
    /// Path 1: whole-node recovery scan pass ended.
    NodeRecoveryPassEnd {
        pass_index: u64,
        target_epoch: u32,
        blobs_scanned: u64,
        blobs_skipped_stored: u64,
        blobs_skipped_not_certified: u64,
        blobs_scheduled: u64,
        has_more_blobs: bool,
        interrupted: bool,
        duration_us: u64,
    },
    /// Path 1: scheduled one blob sync task.
    NodeRecoveryBlobScheduled {
        pass_index: u64,
        target_epoch: u32,
    },
    /// Path 1: `BlobSync` task started.
    BlobSyncStart {
        certified_epoch: u32,
    },
    /// Path 1: `BlobSync` metadata ready.
    BlobSyncMetadataReady {
        was_recovered: bool,
        duration_us: u64,
    },
    /// Path 1: waited for a sliver recovery concurrency permit.
    BlobSyncPermitWait {
        wait_us: u64,
    },
    /// Path 1: single sliver recovery task started.
    BlobSyncSliverStart {
        axis: &'static str,
        pair_index: u16,
    },
    /// Path 1: single sliver recovery finished (including already-stored skip).
    BlobSyncSliverDone {
        axis: &'static str,
        pair_index: u16,
        already_stored: bool,
        recover_us: u64,
        put_us: u64,
        outcome: &'static str,
    },
    /// Path 1: `BlobSync` task finished.
    BlobSyncEnd {
        duration_us: u64,
        outcome: &'static str,
    },
    /// Path 2: shard sync task started.
    ShardSyncTaskStart {
        attempt: u64,
        directly_recover_shard: bool,
    },
    /// Path 2: shard sync task ended.
    ShardSyncTaskEnd {
        attempt: u64,
        directly_recover_shard: bool,
        result: &'static str,
        duration_us: u64,
    },
    /// Path 2: one batch fetched via direct shard transfer.
    ShardDirectTransferBatch {
        sliver_type: &'static str,
        fetched_count: usize,
        fetched_bytes: usize,
        valid_count: usize,
        invalid_count: usize,
        retired_count: usize,
        fetch_us: u64,
        verify_us: u64,
        persist_us: u64,
    },
    /// Path 2: missing sliver recorded in `pending_recover_slivers`.
    ShardMissingEnqueued {
        sliver_type: &'static str,
        reason: &'static str,
    },
    /// Path 2: recovery of one pending missing sliver started.
    ShardMissingRecoverStart {
        sliver_type: &'static str,
    },
    /// Path 2: metadata fetched/loaded for one pending missing sliver.
    ShardMissingMetadataReady {
        sliver_type: &'static str,
        duration_us: u64,
    },
    /// Path 2: erasure recovery + persist completed for one pending missing sliver.
    ShardMissingRecoverDone {
        sliver_type: &'static str,
        pair_index: u16,
        recover_us: u64,
        put_us: u64,
        outcome: &'static str,
    },
}
