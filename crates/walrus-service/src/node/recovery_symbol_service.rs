// Copyright (c) Walrus Foundation
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashMap,
    marker::PhantomData,
    sync::{
        Arc,
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    task::{self, Context, Poll},
    time::Duration,
};

use fastcrypto::hash::Blake2b256;
use futures::{FutureExt as _, future::BoxFuture};
use moka::{notification::RemovalCause, sync::Cache};
use prometheus::IntCounter;
use tokio::sync::oneshot;
use tower::Service;
use walrus_core::{
    BlobId,
    EncodingType,
    Sliver,
    SliverId,
    SliverPairIndex,
    by_axis::{
        Axis,
        {self},
    },
    encoding::{
        DecodingSymbol,
        EitherDecodingSymbol,
        EncodingAxis,
        EncodingConfig,
        EncodingConfigEnum,
        EncodingFactory,
        GeneralRecoverySymbol,
        Primary,
        RecoverySymbolError,
        Secondary,
        SliverData,
        Symbols,
    },
    merkle::MerkleTree,
};
use walrus_utils::metrics::Registry;

use super::{
    recovery_trace::{self, RecoveryTraceEvent},
    thread_pool::{self, BoundedThreadPool},
};
use crate::utils;

walrus_utils::metrics::define_metric_set! {
    #[namespace = "walrus_recovery_symbol_service"]
    /// Metrics for the recovery symbol service and its cache.
    struct RecoverySymbolCacheMetrics {
        #[help = "The total number of requests made against the `RecoverySymbolService`."]
        requests_total: IntCounter[],

        #[help = "The total number of cache misses in the `RecoverySymbolService`."]
        cache_miss_total: IntCounter[],
    }
}

/// The key into the cache.
///
/// The merkle trees for recovery symbols are cached for each source sliver in a blob.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct CacheKey {
    blob_id: BlobId,
    source_id: SliverId,
}

/// Shared key for B1.1 pre-threadpool coalescing and B1.2 expanded-symbol caching.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct InFlightKey {
    blob_id: BlobId,
    source_id: SliverId,
    encoding_type: EncodingType,
}

/// Compute-reuse mode for Phase 2A-3 ablation experiments on `RecoverySymbolService`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum RecoveryComputeReuseMode {
    /// Original Walrus behavior: Merkle tree cache only.
    #[default]
    BaselineB0,
    /// B1.1: Pre-threadpool same-source in-flight coalescing only (no expanded-symbol cache).
    InFlightCoalescingB1_1,
    /// B1.2: Capacity-bounded fixed-TTL expanded-symbol cache only (no coalescing).
    ExpandedSymbolCacheB1_2 {
        /// Maximum total expanded symbol bytes cached in this helper instance.
        max_bytes: u64,
        /// Fixed time-to-live (milliseconds); hits do NOT extend expiration.
        ttl_ms: u64,
    },
}

/// Atomic counters tracking compute-reuse activity even when JSONL tracing is disabled.
#[derive(Debug, Default)]
pub(crate) struct ComputeReuseStats {
    /// Total requests handled by this `RecoverySymbolService` instance.
    pub requests_total: AtomicU64,
    /// Actual RS `recovery_symbols()` executions performed.
    pub encode_calls: AtomicU64,
    /// Actual Merkle tree builds performed.
    pub merkle_build_calls: AtomicU64,
    /// Original-target requests served directly from a warm Merkle cache with zero RS encoding.
    pub orig_warm_fast_hits: AtomicU64,
    /// B1.1 coalescing leader tasks dispatched onto the thread pool.
    pub coalesced_leaders: AtomicU64,
    /// B1.1 follower requests merged into an existing leader before thread-pool submission.
    pub coalesced_followers: AtomicU64,
    /// Maximum number of waiters served by a single B1.1 leader execution.
    pub coalesced_max_batch: AtomicU64,
    /// B1.2 expanded-symbol cache hits on derived targets.
    pub expanded_cache_hits: AtomicU64,
    /// B1.2 expanded-symbol cache insertions.
    pub expanded_cache_inserts: AtomicU64,
    /// B1.2 evictions caused by exceeding `max_bytes` capacity.
    pub expanded_cache_evictions_capacity: AtomicU64,
    /// B1.2 evictions caused by fixed TTL expiration.
    pub expanded_cache_evictions_expired: AtomicU64,
    /// Current tracked byte footprint of cached expanded symbols.
    pub expanded_cache_live_bytes: AtomicU64,
    /// Peak tracked byte footprint of cached expanded symbols.
    pub expanded_cache_peak_bytes: AtomicU64,
}

impl ComputeReuseStats {
    /// Resets all counters to zero for test isolation.
    #[allow(dead_code)]
    pub(crate) fn reset(&self) {
        self.requests_total.store(0, Ordering::Relaxed);
        self.encode_calls.store(0, Ordering::Relaxed);
        self.merkle_build_calls.store(0, Ordering::Relaxed);
        self.orig_warm_fast_hits.store(0, Ordering::Relaxed);
        self.coalesced_leaders.store(0, Ordering::Relaxed);
        self.coalesced_followers.store(0, Ordering::Relaxed);
        self.coalesced_max_batch.store(0, Ordering::Relaxed);
        self.expanded_cache_hits.store(0, Ordering::Relaxed);
        self.expanded_cache_inserts.store(0, Ordering::Relaxed);
        self.expanded_cache_evictions_capacity
            .store(0, Ordering::Relaxed);
        self.expanded_cache_evictions_expired
            .store(0, Ordering::Relaxed);
        self.expanded_cache_live_bytes.store(0, Ordering::Relaxed);
        self.expanded_cache_peak_bytes.store(0, Ordering::Relaxed);
    }

    fn record_insert_bytes(&self, bytes: u64) {
        let new_live = self
            .expanded_cache_live_bytes
            .fetch_add(bytes, Ordering::Relaxed)
            .saturating_add(bytes);
        self.expanded_cache_peak_bytes
            .fetch_max(new_live, Ordering::Relaxed);
    }

    fn record_evict_bytes(&self, bytes: u64) {
        let _ = self
            .expanded_cache_live_bytes
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(bytes))
            });
    }
}

#[derive(Debug)]
struct CoalesceWaiter {
    target_pair_index: SliverPairIndex,
    arrival_ts_us: u64,
    request_origin: &'static str,
    tx: oneshot::Sender<Result<GeneralRecoverySymbol, RecoverySymbolError>>,
}

type InFlightMap = Arc<Mutex<HashMap<InFlightKey, Vec<CoalesceWaiter>>>>;

/// Ensures an in-flight coalescing entry is removed even if the leader task panics.
struct InFlightCleanupGuard {
    map: InFlightMap,
    key: Option<InFlightKey>,
}

impl InFlightCleanupGuard {
    fn drain_waiters(&mut self) -> Vec<CoalesceWaiter> {
        let Some(key) = self.key.take() else {
            return Vec::new();
        };
        let mut guard = self.map.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove(&key).unwrap_or_default()
    }
}

impl Drop for InFlightCleanupGuard {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            let mut guard = self.map.lock().unwrap_or_else(|e| e.into_inner());
            let _ = guard.remove(&key);
        }
    }
}

/// A request to construct a recovery symbol from a sliver.
#[derive(Debug, Clone)]
pub(crate) struct RecoverySymbolRequest {
    /// The blob ID from which the sliver is taken.
    pub blob_id: BlobId,
    /// The source sliver from which the recovery symbol is taken.
    pub source_sliver: Arc<Sliver>,
    /// The encoding type of the source sliver.
    pub encoding_type: EncodingType,
    /// The index of the sliver on the orthogonal axis which is being recovered.
    pub target_pair_index: SliverPairIndex,
}

/// Service used to create recovery symbols from a sliver.
///
/// Expansion of the sliver and construction of the merkle tree is performed on CPU thread-pool.
///
/// The service also caches the merkle trees used to construct the proofs from a sliver. This
/// allows faster construction of any other recovery symbols from that same source sliver.
///
/// The sliver itself is not cached and must be provided, which ensures that the storage node is
/// still storing the sliver.
///
/// # Cache capacity
///
/// The maximum number of merkle trees that can be stored can be specified with
/// `max_cache_capacity`. The memory usage of the cache can be estimated with
/// `n_shards * max_cache_capacity * 64 B`.
///
/// A storage node stores 2 slivers per blob per owned shard, and so can cache the slivers for
/// `max_cache_capacity / 2` blobs per owned shard.
///
/// So, for a system with with 1000 shards
/// - 1,000 capacity = 64 MB = 500 blobs @ 1 shard | 25 blobs @ 20 | 5 blobs @ 100
/// - 5,000 capacity = 320 MB = 2,500 blobs @ 1 shard | 125 blobs @ 20 | 25 blobs @ 100
/// - 7,500 capacity = 480 MB = 3,750 blobs @ 1 shard | 187 blobs @ 20 | 37 blobs @ 100
/// - 20,000 capacity = 1280 MB = 10,000 blobs @ 1 shard | 500 blobs @ 20 | 100 blobs @ 100
#[derive(Clone, Debug)]
pub(crate) struct RecoverySymbolService {
    cache: Cache<CacheKey, Arc<MerkleTree<Blake2b256>>>,
    thread_pool: BoundedThreadPool,
    encoding_config: Arc<EncodingConfig>,
    metrics: RecoverySymbolCacheMetrics,
    helper_node_id: Option<String>,
    request_origin: &'static str,
    reuse_mode: RecoveryComputeReuseMode,
    in_flight: Option<InFlightMap>,
    expanded_cache: Option<Cache<InFlightKey, Arc<Symbols>>>,
    reuse_stats: Arc<ComputeReuseStats>,
}

impl RecoverySymbolService {
    /// Create a new instance of `RecoverySymbolService` with the specified capacity.
    pub(crate) fn new(
        max_cache_capacity: u64,
        encoding_config: Arc<EncodingConfig>,
        thread_pool: BoundedThreadPool,
        registry: &Registry,
    ) -> Self {
        let cache = Cache::builder()
            .name("recovery_symbol_cache")
            .max_capacity(max_cache_capacity)
            .build();
        Self {
            cache,
            thread_pool,
            encoding_config,
            metrics: RecoverySymbolCacheMetrics::new(registry),
            helper_node_id: None,
            request_origin: "recovery",
            reuse_mode: RecoveryComputeReuseMode::BaselineB0,
            in_flight: None,
            expanded_cache: None,
            reuse_stats: Arc::new(ComputeReuseStats::default()),
        }
    }

    /// Configures the Phase 2A-3 compute-reuse mode (B0, B1.1, or B1.2).
    #[allow(dead_code)]
    pub(crate) fn with_compute_reuse_mode(mut self, mode: RecoveryComputeReuseMode) -> Self {
        self.reuse_mode = mode;
        match mode {
            RecoveryComputeReuseMode::BaselineB0 => {
                self.in_flight = None;
                self.expanded_cache = None;
            }
            RecoveryComputeReuseMode::InFlightCoalescingB1_1 => {
                self.in_flight = Some(Arc::new(Mutex::new(HashMap::new())));
                self.expanded_cache = None;
            }
            RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 { max_bytes, ttl_ms } => {
                self.in_flight = None;
                let stats_for_evict = Arc::clone(&self.reuse_stats);
                let cache = Cache::builder()
                    .name("recovery_expanded_symbols_cache")
                    .weigher(|_k: &InFlightKey, v: &Arc<Symbols>| {
                        v.data().len().try_into().unwrap_or(u32::MAX)
                    })
                    .max_capacity(max_bytes)
                    .time_to_live(Duration::from_millis(ttl_ms))
                    .eviction_listener(move |_k, v: Arc<Symbols>, cause| {
                        stats_for_evict.record_evict_bytes(v.data().len() as u64);
                        match cause {
                            RemovalCause::Size => {
                                stats_for_evict
                                    .expanded_cache_evictions_capacity
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                            RemovalCause::Expired => {
                                stats_for_evict
                                    .expanded_cache_evictions_expired
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                            RemovalCause::Explicit | RemovalCause::Replaced => {}
                        }
                    })
                    .build();
                self.expanded_cache = Some(cache);
            }
        }
        self
    }

    /// Returns a handle to this service instance's atomic compute-reuse counters.
    #[allow(dead_code)]
    pub(crate) fn compute_reuse_stats(&self) -> Arc<ComputeReuseStats> {
        Arc::clone(&self.reuse_stats)
    }

    /// Flushes deferred moka maintenance tasks so eviction counters reflect current cache state.
    #[allow(dead_code)]
    pub(crate) fn flush_expanded_cache_metrics(&self) {
        if let Some(ec) = &self.expanded_cache {
            ec.run_pending_tasks();
        }
    }

    /// Attaches an optional node identifier used for recovery trace attribution.
    pub(crate) fn with_helper_node_id(mut self, node_id: String) -> Self {
        self.helper_node_id = Some(node_id);
        self
    }

    /// Labels requests emitted through this cloned service handle (e.g. `"recovery"` or
    /// `"foreground"`), while sharing the underlying cache and thread pool.
    #[allow(dead_code)]
    pub(crate) fn with_request_origin(mut self, origin: &'static str) -> Self {
        self.request_origin = origin;
        self
    }

    /// Clears the recovery symbol Merkle cache (and B1.2 expanded cache if enabled) for tests.
    #[cfg(any(test, feature = "test-utils"))]
    #[allow(dead_code)]
    pub(crate) fn clear_cache_for_test(&self) {
        self.cache.invalidate_all();
        self.cache.run_pending_tasks();
        if let Some(ec) = &self.expanded_cache {
            ec.invalidate_all();
            ec.run_pending_tasks();
        }
        self.reuse_stats
            .expanded_cache_live_bytes
            .store(0, Ordering::Relaxed);
    }

    /// Resets atomic compute-reuse counters for tests.
    #[cfg(any(test, feature = "test-utils"))]
    #[allow(dead_code)]
    pub(crate) fn reset_stats_for_test(&self) {
        self.reuse_stats.reset();
    }

    fn proof_from_cache_or_build<F>(
        &self,
        cache_key: CacheKey,
        target_index: usize,
        recovery_symbols: F,
    ) -> Result<
        (
            walrus_core::merkle::MerkleProof<Blake2b256>,
            &'static str,
            u8,
            u64,
            u64,
            u64,
        ),
        RecoverySymbolError,
    >
    where
        F: FnOnce() -> Result<(Symbols, u64), RecoverySymbolError>,
    {
        if let Some(tree) = self.cache.get(&cache_key) {
            let t_extract = std::time::Instant::now();
            let proof = tree
                .get_proof(target_index)
                .expect("bound already checked above");
            let proof_extract_us = t_extract.elapsed().as_micros() as u64;
            return Ok((proof, "fast_get", 0, 0, 0, proof_extract_us));
        }

        let mut built_here = false;
        let mut encode_us = 0u64;
        let mut merkle_build_us = 0u64;
        let tree = self
            .cache
            .try_get_with::<_, RecoverySymbolError>(cache_key.clone(), || {
                built_here = true;
                self.metrics.cache_miss_total.inc();
                let (symbols, enc_us) = recovery_symbols()?;
                encode_us = enc_us;
                let t_mrk = std::time::Instant::now();
                let tree = MerkleTree::<Blake2b256>::build(symbols.to_symbols());
                merkle_build_us = t_mrk.elapsed().as_micros() as u64;
                Ok(Arc::new(tree))
            })
            .map_err(Arc::unwrap_or_clone)?;

        let t_extract = std::time::Instant::now();
        let proof = tree
            .get_proof(target_index)
            .expect("bound already checked above");
        let proof_extract_us = t_extract.elapsed().as_micros() as u64;
        let cache_state = if built_here { "miss" } else { "coalesced_hit" };
        let merkle_build_calls = u8::from(built_here);
        Ok((
            proof,
            cache_state,
            merkle_build_calls,
            encode_us,
            merkle_build_us,
            proof_extract_us,
        ))
    }

    fn handle_request_and_cache(
        &self,
        req: RecoverySymbolRequest,
        arrival_ts_us: u64,
    ) -> Result<GeneralRecoverySymbol, RecoverySymbolError> {
        let exec_start_ts_us = recovery_trace::now_us();
        let exec_start = std::time::Instant::now();
        let config = self.encoding_config.get_for_type(req.encoding_type);

        let cache_key = CacheKey {
            blob_id: req.blob_id,
            source_id: by_axis::map!(req.source_sliver.as_ref().as_ref(), |s| s.index),
        };

        self.metrics.requests_total.inc();
        self.reuse_stats
            .requests_total
            .fetch_add(1, Ordering::Relaxed);

        match req.source_sliver.r#type() {
            Axis::Primary => self.get_recovery_symbol(
                cache_key,
                req.encoding_type,
                SharedSliverData::<Primary>::new(req.source_sliver),
                req.target_pair_index,
                &config,
                arrival_ts_us,
                exec_start_ts_us,
                exec_start,
            ),
            Axis::Secondary => self.get_recovery_symbol(
                cache_key,
                req.encoding_type,
                SharedSliverData::<Secondary>::new(req.source_sliver),
                req.target_pair_index,
                &config,
                arrival_ts_us,
                exec_start_ts_us,
                exec_start,
            ),
        }
    }

    fn run_b1_1_leader(
        &self,
        key: InFlightKey,
        source_sliver: Arc<Sliver>,
        leader_arrival_ts_us: u64,
    ) {
        let Some(in_flight) = &self.in_flight else {
            return;
        };
        let mut cleanup = InFlightCleanupGuard {
            map: Arc::clone(in_flight),
            key: Some(key.clone()),
        };

        let exec_start_ts_us = recovery_trace::now_us();
        let exec_start = std::time::Instant::now();
        let config = self.encoding_config.get_for_type(key.encoding_type);
        let cache_key = CacheKey {
            blob_id: key.blob_id,
            source_id: key.source_id,
        };

        let compute_res = match source_sliver.r#type() {
            Axis::Primary => self.compute_shared_for_b1_1(
                &cache_key,
                SharedSliverData::<Primary>::new(Arc::clone(&source_sliver)),
                &config,
            ),
            Axis::Secondary => self.compute_shared_for_b1_1(
                &cache_key,
                SharedSliverData::<Secondary>::new(Arc::clone(&source_sliver)),
                &config,
            ),
        };

        let waiters = cleanup.drain_waiters();
        if !waiters.is_empty() {
            self.reuse_stats
                .coalesced_max_batch
                .fetch_max(waiters.len() as u64, Ordering::Relaxed);
        }

        match compute_res {
            Err(err) => {
                for w in waiters {
                    let _ = w.tx.send(Err(err.clone()));
                }
            }
            Ok((symbols, tree, encode_us, merkle_build_us, built_merkle)) => {
                for (idx, w) in waiters.into_iter().enumerate() {
                    self.metrics.requests_total.inc();
                    self.reuse_stats
                        .requests_total
                        .fetch_add(1, Ordering::Relaxed);
                    if w.tx.is_closed() {
                        continue;
                    }
                    let built = match source_sliver.r#type() {
                        Axis::Primary => self.extract_symbol_from_shared(
                            SharedSliverData::<Primary>::new(Arc::clone(&source_sliver)),
                            w.target_pair_index,
                            &config,
                            &symbols,
                            &tree,
                        ),
                        Axis::Secondary => self.extract_symbol_from_shared(
                            SharedSliverData::<Secondary>::new(Arc::clone(&source_sliver)),
                            w.target_pair_index,
                            &config,
                            &symbols,
                            &tree,
                        ),
                    };
                    if let Ok((sym, symbol_bytes, target_sliver_index, is_source_target, proof_extract_us)) =
                        &built
                        && recovery_trace::is_enabled()
                    {
                        let finish_ts_us = recovery_trace::now_us();
                        let exec_us = exec_start.elapsed().as_micros() as u64;
                        let queue_wait_us = exec_start_ts_us.saturating_sub(w.arrival_ts_us);
                        let proof_bytes = bcs::serialized_size(sym)
                            .unwrap_or(0)
                            .saturating_sub(*symbol_bytes);
                        let is_leader = idx == 0;
                        recovery_trace::emit(
                            self.helper_node_id.as_deref(),
                            None,
                            Some(key.blob_id.to_string()),
                            None,
                            RecoveryTraceEvent::HelperSymbolServed {
                                source_axis: match source_sliver.r#type() {
                                    Axis::Primary => Primary::NAME,
                                    Axis::Secondary => Secondary::NAME,
                                },
                                source_sliver_index: key.source_id.index().get(),
                                target_pair_index: w.target_pair_index.0,
                                target_sliver_index: *target_sliver_index,
                                is_source_target: *is_source_target,
                                request_origin: w.request_origin,
                                receiver_id: None,
                                arrival_ts_us: if is_leader {
                                    leader_arrival_ts_us
                                } else {
                                    w.arrival_ts_us
                                },
                                exec_start_ts_us,
                                finish_ts_us,
                                queue_wait_us,
                                exec_us,
                                encode_calls: u8::from(is_leader),
                                merkle_build_calls: u8::from(is_leader && built_merkle),
                                cache_state: if is_leader {
                                    "b1_1_leader"
                                } else {
                                    "b1_1_coalesced"
                                },
                                encode_us: if is_leader { encode_us } else { 0 },
                                merkle_build_us: if is_leader { merkle_build_us } else { 0 },
                                proof_extract_us: *proof_extract_us,
                                symbol_bytes: *symbol_bytes,
                                proof_bytes,
                                status: "ok",
                            },
                        );
                    }
                    let _ = w.tx.send(built.map(|(sym, ..)| sym));
                }
            }
        }
    }

    fn compute_shared_for_b1_1<T: EncodingAxis>(
        &self,
        cache_key: &CacheKey,
        sliver: SharedSliverData<T>,
        config: &EncodingConfigEnum,
    ) -> Result<(Symbols, Arc<MerkleTree<Blake2b256>>, u64, u64, bool), RecoverySymbolError>
    where
        SharedSliverData<T>: AsRef<SliverData<T>>,
    {
        let t_enc = std::time::Instant::now();
        let symbols = sliver.as_ref().recovery_symbols(config)?;
        let encode_us = t_enc.elapsed().as_micros() as u64;
        self.reuse_stats.encode_calls.fetch_add(1, Ordering::Relaxed);

        if let Some(tree) = self.cache.get(cache_key) {
            return Ok((symbols, tree, encode_us, 0, false));
        }

        let mut built_merkle = false;
        let mut merkle_build_us = 0u64;
        let tree = self
            .cache
            .try_get_with::<_, RecoverySymbolError>(cache_key.clone(), || {
                built_merkle = true;
                self.metrics.cache_miss_total.inc();
                self.reuse_stats
                    .merkle_build_calls
                    .fetch_add(1, Ordering::Relaxed);
                let t_mrk = std::time::Instant::now();
                let tree = MerkleTree::<Blake2b256>::build(symbols.to_symbols());
                merkle_build_us = t_mrk.elapsed().as_micros() as u64;
                Ok(Arc::new(tree))
            })
            .map_err(Arc::unwrap_or_clone)?;
        Ok((symbols, tree, encode_us, merkle_build_us, built_merkle))
    }

    fn extract_symbol_from_shared<T: EncodingAxis>(
        &self,
        sliver: SharedSliverData<T>,
        target_pair_index: SliverPairIndex,
        config: &EncodingConfigEnum,
        symbols: &Symbols,
        tree: &MerkleTree<Blake2b256>,
    ) -> Result<(GeneralRecoverySymbol, usize, u16, bool, u64), RecoverySymbolError>
    where
        DecodingSymbol<T::OrthogonalAxis>: Into<EitherDecodingSymbol>,
        SharedSliverData<T>: AsRef<SliverData<T>>,
    {
        let sliver_ref = sliver.as_ref();
        let target_sliver_index =
            target_pair_index.to_sliver_index::<T::OrthogonalAxis>(config.n_shards());
        let is_source_target = usize::from(target_sliver_index.get()) < sliver_ref.symbols.len();
        let decoding_symbol = if is_source_target {
            let symbol_bytes = sliver_ref.symbols[target_sliver_index.as_usize()].to_vec();
            DecodingSymbol::<T::OrthogonalAxis>::new(sliver_ref.index.get(), symbol_bytes)
        } else {
            symbols
                .decoding_symbol_at(target_sliver_index.as_usize(), sliver_ref.index.into())
                .expect("we have exactly `n_shards` symbols and the bound was checked")
        };
        let symbol_len = decoding_symbol.data.len();
        let t_extract = std::time::Instant::now();
        let proof = tree
            .get_proof(target_sliver_index.as_usize())
            .expect("bound already checked above");
        let proof_extract_us = t_extract.elapsed().as_micros() as u64;
        let sym = GeneralRecoverySymbol::from_recovery_symbol(
            decoding_symbol.with_proof(proof),
            target_sliver_index,
        );
        Ok((
            sym,
            symbol_len,
            target_sliver_index.get(),
            is_source_target,
            proof_extract_us,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn get_recovery_symbol<T: EncodingAxis>(
        &self,
        cache_key: CacheKey,
        encoding_type: EncodingType,
        sliver: SharedSliverData<T>,
        target_pair_index: SliverPairIndex,
        config: &EncodingConfigEnum,
        arrival_ts_us: u64,
        exec_start_ts_us: u64,
        exec_start: std::time::Instant,
    ) -> Result<GeneralRecoverySymbol, RecoverySymbolError>
    where
        DecodingSymbol<T::OrthogonalAxis>: Into<EitherDecodingSymbol>,
        SharedSliverData<T>: AsRef<SliverData<T>>,
    {
        let sliver_ref = sliver.as_ref();
        let source_sliver_index = sliver_ref.index.get();
        let blob_id = cache_key.blob_id;
        let target_sliver_index =
            target_pair_index.to_sliver_index::<T::OrthogonalAxis>(config.n_shards());
        let is_source_target = usize::from(target_sliver_index.get()) < sliver_ref.symbols.len();

        let (
            result,
            symbol_bytes,
            encode_calls,
            merkle_build_calls,
            cache_state,
            encode_us,
            merkle_build_us,
            proof_extract_us,
        ) = if let Some(expanded_cache) = &self.expanded_cache {
            let inflight_key = InFlightKey {
                blob_id,
                source_id: cache_key.source_id,
                encoding_type,
            };
            if is_source_target {
                if let Some(tree) = self.cache.get(&cache_key) {
                    // Preserve original-target warm fast path (zero RS encoding, no expanded cache touch).
                    self.reuse_stats
                        .orig_warm_fast_hits
                        .fetch_add(1, Ordering::Relaxed);
                    let symbol_bytes = sliver_ref.symbols[target_sliver_index.as_usize()].to_vec();
                    let symbol_len = symbol_bytes.len();
                    let decoding_symbol = DecodingSymbol::<T::OrthogonalAxis>::new(
                        sliver_ref.index.get(),
                        symbol_bytes,
                    );
                    let t_extract = std::time::Instant::now();
                    let proof = tree
                        .get_proof(target_sliver_index.as_usize())
                        .expect("bound already checked above");
                    let extract_us = t_extract.elapsed().as_micros() as u64;
                    let sym = GeneralRecoverySymbol::from_recovery_symbol(
                        decoding_symbol.with_proof(proof),
                        target_sliver_index,
                    );
                    (sym, symbol_len, 0u8, 0u8, "fast_get", 0u64, 0u64, extract_us)
                } else {
                    // Cold original-target: compute expanded symbols once, cache for derived reuse.
                    let t_enc = std::time::Instant::now();
                    let symbols = Arc::new(sliver_ref.recovery_symbols(config)?);
                    let enc_us = t_enc.elapsed().as_micros() as u64;
                    self.reuse_stats.encode_calls.fetch_add(1, Ordering::Relaxed);
                    let weight = symbols.data().len() as u64;
                    expanded_cache.insert(inflight_key, Arc::clone(&symbols));
                    self.reuse_stats
                        .expanded_cache_inserts
                        .fetch_add(1, Ordering::Relaxed);
                    self.reuse_stats.record_insert_bytes(weight);

                    let symbols_for_mrk = Arc::clone(&symbols);
                    let mut built_here = false;
                    let mut mrk_us = 0u64;
                    let tree = self
                        .cache
                        .try_get_with::<_, RecoverySymbolError>(cache_key, || {
                            built_here = true;
                            self.metrics.cache_miss_total.inc();
                            self.reuse_stats
                                .merkle_build_calls
                                .fetch_add(1, Ordering::Relaxed);
                            let t_mrk = std::time::Instant::now();
                            let tree =
                                MerkleTree::<Blake2b256>::build(symbols_for_mrk.to_symbols());
                            mrk_us = t_mrk.elapsed().as_micros() as u64;
                            Ok(Arc::new(tree))
                        })
                        .map_err(Arc::unwrap_or_clone)?;
                    let symbol_bytes = sliver_ref.symbols[target_sliver_index.as_usize()].to_vec();
                    let symbol_len = symbol_bytes.len();
                    let decoding_symbol = DecodingSymbol::<T::OrthogonalAxis>::new(
                        sliver_ref.index.get(),
                        symbol_bytes,
                    );
                    let t_extract = std::time::Instant::now();
                    let proof = tree
                        .get_proof(target_sliver_index.as_usize())
                        .expect("bound already checked above");
                    let extract_us = t_extract.elapsed().as_micros() as u64;
                    let sym = GeneralRecoverySymbol::from_recovery_symbol(
                        decoding_symbol.with_proof(proof),
                        target_sliver_index,
                    );
                    (
                        sym,
                        symbol_len,
                        1u8,
                        u8::from(built_here),
                        if built_here {
                            "b1_2_orig_cold_insert"
                        } else {
                            "coalesced_hit"
                        },
                        enc_us,
                        mrk_us,
                        extract_us,
                    )
                }
            } else {
                // Derived target: check B1.2 expanded-symbol cache first (fixed TTL, no refresh).
                let (symbols, cache_hit, enc_us) = if let Some(cached) =
                    expanded_cache.get(&inflight_key)
                {
                    self.reuse_stats
                        .expanded_cache_hits
                        .fetch_add(1, Ordering::Relaxed);
                    (cached, true, 0u64)
                } else {
                    let t_enc = std::time::Instant::now();
                    let computed = Arc::new(sliver_ref.recovery_symbols(config)?);
                    let enc_us = t_enc.elapsed().as_micros() as u64;
                    self.reuse_stats.encode_calls.fetch_add(1, Ordering::Relaxed);
                    let weight = computed.data().len() as u64;
                    expanded_cache.insert(inflight_key, Arc::clone(&computed));
                    self.reuse_stats
                        .expanded_cache_inserts
                        .fetch_add(1, Ordering::Relaxed);
                    self.reuse_stats.record_insert_bytes(weight);
                    (computed, false, enc_us)
                };
                let decoding_symbol = symbols
                    .decoding_symbol_at(target_sliver_index.as_usize(), sliver_ref.index.into())
                    .expect("we have exactly `n_shards` symbols and the bound was checked");
                let symbol_len = decoding_symbol.data.len();

                let (proof, mrk_state, mrk_calls, _unused_enc, mrk_us, extract_us) =
                    if let Some(tree) = self.cache.get(&cache_key) {
                        let t_extract = std::time::Instant::now();
                        let proof = tree
                            .get_proof(target_sliver_index.as_usize())
                            .expect("bound already checked above");
                        (
                            proof,
                            "fast_get",
                            0u8,
                            0u64,
                            0u64,
                            t_extract.elapsed().as_micros() as u64,
                        )
                    } else {
                        let symbols_for_mrk = Arc::clone(&symbols);
                        let mut built_here = false;
                        let mut mrk_us = 0u64;
                        let tree = self
                            .cache
                            .try_get_with::<_, RecoverySymbolError>(cache_key, || {
                                built_here = true;
                                self.metrics.cache_miss_total.inc();
                                self.reuse_stats
                                    .merkle_build_calls
                                    .fetch_add(1, Ordering::Relaxed);
                                let t_mrk = std::time::Instant::now();
                                let tree =
                                    MerkleTree::<Blake2b256>::build(symbols_for_mrk.to_symbols());
                                mrk_us = t_mrk.elapsed().as_micros() as u64;
                                Ok(Arc::new(tree))
                            })
                            .map_err(Arc::unwrap_or_clone)?;
                        let t_extract = std::time::Instant::now();
                        let proof = tree
                            .get_proof(target_sliver_index.as_usize())
                            .expect("bound already checked above");
                        (
                            proof,
                            if built_here { "miss" } else { "coalesced_hit" },
                            u8::from(built_here),
                            0u64,
                            mrk_us,
                            t_extract.elapsed().as_micros() as u64,
                        )
                    };
                let sym = GeneralRecoverySymbol::from_recovery_symbol(
                    decoding_symbol.with_proof(proof),
                    target_sliver_index,
                );
                let final_state = if cache_hit {
                    "b1_2_expanded_hit"
                } else {
                    mrk_state
                };
                (
                    sym,
                    symbol_len,
                    u8::from(!cache_hit),
                    mrk_calls,
                    final_state,
                    enc_us,
                    mrk_us,
                    extract_us,
                )
            }
        } else if is_source_target {
            let symbol_bytes = sliver_ref.symbols[target_sliver_index.as_usize()].to_vec();
            let symbol_len = symbol_bytes.len();
            let sliver_index = sliver_ref.index;
            let decoding_symbol =
                DecodingSymbol::<T::OrthogonalAxis>::new(sliver_index.get(), symbol_bytes);

            let (proof, cache_state, merkle_build_calls, enc_us, mrk_us, extract_us) = self
                .proof_from_cache_or_build(cache_key, target_sliver_index.as_usize(), move || {
                    let t_enc = std::time::Instant::now();
                    let rs = sliver.as_ref().recovery_symbols(config)?;
                    self.reuse_stats.encode_calls.fetch_add(1, Ordering::Relaxed);
                    Ok((rs, t_enc.elapsed().as_micros() as u64))
                })?;
            if cache_state == "fast_get" {
                self.reuse_stats
                    .orig_warm_fast_hits
                    .fetch_add(1, Ordering::Relaxed);
            }
            if merkle_build_calls > 0 {
                self.reuse_stats
                    .merkle_build_calls
                    .fetch_add(merkle_build_calls as u64, Ordering::Relaxed);
            }
            let encode_calls = merkle_build_calls;

            let sym = GeneralRecoverySymbol::from_recovery_symbol(
                decoding_symbol.with_proof(proof),
                target_sliver_index,
            );
            (
                sym,
                symbol_len,
                encode_calls,
                merkle_build_calls,
                cache_state,
                enc_us,
                mrk_us,
                extract_us,
            )
        } else {
            // Compute recovery symbols to derive the decoding symbol, and pass them to the cache
            // on miss to build the proof merkle tree.
            let t_enc = std::time::Instant::now();
            let recovery_symbols = sliver_ref.recovery_symbols(config)?;
            let enc_us = t_enc.elapsed().as_micros() as u64;
            self.reuse_stats.encode_calls.fetch_add(1, Ordering::Relaxed);
            let decoding_symbol = recovery_symbols
                .decoding_symbol_at(target_sliver_index.as_usize(), sliver_ref.index.into())
                .expect("we have exactly `n_shards` symbols and the bound was checked");
            let symbol_len = decoding_symbol.data.len();

            let (proof, cache_state, merkle_build_calls, _unused_enc, mrk_us, extract_us) = self
                .proof_from_cache_or_build(cache_key, target_sliver_index.as_usize(), move || {
                    Ok((recovery_symbols, enc_us))
                })?;
            if merkle_build_calls > 0 {
                self.reuse_stats
                    .merkle_build_calls
                    .fetch_add(merkle_build_calls as u64, Ordering::Relaxed);
            }

            let sym = GeneralRecoverySymbol::from_recovery_symbol(
                decoding_symbol.with_proof(proof),
                target_sliver_index,
            );
            (
                sym,
                symbol_len,
                1u8,
                merkle_build_calls,
                cache_state,
                enc_us,
                mrk_us,
                extract_us,
            )
        };

        if recovery_trace::is_enabled() {
            let finish_ts_us = recovery_trace::now_us();
            let exec_us = exec_start.elapsed().as_micros() as u64;
            let queue_wait_us = exec_start_ts_us.saturating_sub(arrival_ts_us);
            let proof_bytes = bcs::serialized_size(&result)
                .unwrap_or(0)
                .saturating_sub(symbol_bytes);
            recovery_trace::emit(
                self.helper_node_id.as_deref(),
                None,
                Some(blob_id.to_string()),
                None,
                RecoveryTraceEvent::HelperSymbolServed {
                    source_axis: T::NAME,
                    source_sliver_index,
                    target_pair_index: target_pair_index.0,
                    target_sliver_index: target_sliver_index.get(),
                    is_source_target,
                    request_origin: self.request_origin,
                    receiver_id: None,
                    arrival_ts_us,
                    exec_start_ts_us,
                    finish_ts_us,
                    queue_wait_us,
                    exec_us,
                    encode_calls,
                    merkle_build_calls,
                    cache_state,
                    encode_us,
                    merkle_build_us,
                    proof_extract_us,
                    symbol_bytes,
                    proof_bytes,
                    status: "ok",
                },
            );
        }

        Ok(result)
    }
}

impl Service<RecoverySymbolRequest> for RecoverySymbolService {
    type Response = GeneralRecoverySymbol;
    type Error = RecoverySymbolError;
    type Future = BoxFuture<'static, Result<Self::Response, Self::Error>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        let result = task::ready!(<BoundedThreadPool as Service<fn()>>::poll_ready(
            &mut self.thread_pool,
            cx
        ));

        thread_pool::unwrap_or_resume_panic(result);

        Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: RecoverySymbolRequest) -> Self::Future {
        let mut this = utils::clone_ready_service(self);
        let mut thread_pool = utils::clone_ready_service::<_, fn()>(&mut this.thread_pool);
        let arrival_ts_us = recovery_trace::now_us();

        if let Some(in_flight) = &this.in_flight {
            let config = this.encoding_config.get_for_type(req.encoding_type);
            let source_id = by_axis::map!(req.source_sliver.as_ref().as_ref(), |s| s.index);
            let cache_key = CacheKey {
                blob_id: req.blob_id,
                source_id,
            };
            let is_source_target = is_source_target_for_req(&req, &config);
            if is_source_target && this.cache.get(&cache_key).is_some() {
                // Preserve original-target warm fast path without joining coalescing groups.
                return async move {
                    thread_pool
                        .call(move || this.handle_request_and_cache(req, arrival_ts_us))
                        .map(thread_pool::unwrap_or_resume_panic)
                        .await
                }
                .boxed();
            }

            let key = InFlightKey {
                blob_id: req.blob_id,
                source_id,
                encoding_type: req.encoding_type,
            };
            let (tx, rx) = oneshot::channel();
            let waiter = CoalesceWaiter {
                target_pair_index: req.target_pair_index,
                arrival_ts_us,
                request_origin: this.request_origin,
                tx,
            };

            let became_leader = {
                let mut map = in_flight.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(waiters) = map.get_mut(&key) {
                    waiters.push(waiter);
                    this.reuse_stats
                        .coalesced_followers
                        .fetch_add(1, Ordering::Relaxed);
                    false
                } else {
                    map.insert(key.clone(), vec![waiter]);
                    this.reuse_stats
                        .coalesced_leaders
                        .fetch_add(1, Ordering::Relaxed);
                    true
                }
            };

            if became_leader {
                let source_sliver = req.source_sliver;
                // Synchronously submit the leader task to the thread pool and detach its permit
                // lifecycle so cancelling the leader's returned future still delivers results to
                // all non-cancelled followers and always cleans up `in_flight`.
                let pool_fut =
                    thread_pool.call(move || this.run_b1_1_leader(key, source_sliver, arrival_ts_us));
                tokio::spawn(async move {
                    let _ = pool_fut.await;
                });
            } else {
                // Follower releases its concurrency permit immediately without entering Rayon.
                drop(thread_pool);
            }

            return async move {
                rx.await
                    .expect("B1.1 coalescing leader dropped waiter without sending result")
            }
            .boxed();
        }

        async move {
            thread_pool
                .call(move || this.handle_request_and_cache(req, arrival_ts_us))
                .map(thread_pool::unwrap_or_resume_panic)
                .await
        }
        .boxed()
    }
}

fn is_source_target_for_req(req: &RecoverySymbolRequest, config: &EncodingConfigEnum) -> bool {
    match req.source_sliver.as_ref() {
        by_axis::ByAxis::Primary(s) => {
            let target_idx = req
                .target_pair_index
                .to_sliver_index::<Secondary>(config.n_shards());
            usize::from(target_idx.get()) < s.symbols.len()
        }
        by_axis::ByAxis::Secondary(s) => {
            let target_idx = req
                .target_pair_index
                .to_sliver_index::<Primary>(config.n_shards());
            usize::from(target_idx.get()) < s.symbols.len()
        }
    }
}

#[derive(Debug, Clone)]
struct SharedSliverData<T> {
    // INV: The Sliver's inner type always matches T
    inner: Arc<Sliver>,
    _phantom: PhantomData<T>,
}

impl SharedSliverData<Primary> {
    fn new(inner: Arc<Sliver>) -> Self {
        assert!(matches!(inner.as_ref(), by_axis::ByAxis::Primary(_)));
        Self {
            inner,
            _phantom: Default::default(),
        }
    }
}

impl SharedSliverData<Secondary> {
    fn new(inner: Arc<Sliver>) -> Self {
        assert!(matches!(inner.as_ref(), by_axis::ByAxis::Secondary(_)));
        Self {
            inner,
            _phantom: Default::default(),
        }
    }
}

impl AsRef<SliverData<Primary>> for SharedSliverData<Primary> {
    fn as_ref(&self) -> &SliverData<Primary> {
        match self.inner.as_ref() {
            by_axis::ByAxis::Primary(primary) => primary,
            by_axis::ByAxis::Secondary(_) => unreachable!("cannot be constructed"),
        }
    }
}

impl AsRef<SliverData<Secondary>> for SharedSliverData<Secondary> {
    fn as_ref(&self) -> &SliverData<Secondary> {
        match self.inner.as_ref() {
            by_axis::ByAxis::Secondary(secondary) => secondary,
            by_axis::ByAxis::Primary(_) => unreachable!("cannot be constructed"),
        }
    }
}

#[cfg(test)]
mod tests {
    use futures::stream;
    use rayon::ThreadPoolBuilder as RayonThreadPoolBuilder;
    use thread_pool::{RayonThreadPool, ThreadPoolBuilder, TokioBlockingPool};
    use tokio_stream::StreamExt as _;
    use tower::ServiceExt as _;
    use walrus_core::{
        SliverId,
        SliverIndex,
        encoding::{EncodingFactory, PrimarySliver, SliverPair},
        metadata::VerifiedBlobMetadataWithId,
    };
    use walrus_test_utils::{Result as TestResult, async_param_test};

    use super::*;

    enum ThreadPoolType {
        Rayon,
        Tokio,
    }

    fn symbol_service(
        config: Arc<EncodingConfig>,
        pool_type: ThreadPoolType,
    ) -> RecoverySymbolService {
        let mut builder = ThreadPoolBuilder::default();

        match pool_type {
            ThreadPoolType::Rayon => {
                builder.rayon(RayonThreadPool::new(
                    RayonThreadPoolBuilder::new()
                        .num_threads(1)
                        .build()
                        .expect("thread pool construction must succeed")
                        .into(),
                ));
            }
            ThreadPoolType::Tokio => {
                builder.tokio(TokioBlockingPool::default());
            }
        };

        RecoverySymbolService::new(10, config, builder.build_bounded(), &Registry::default())
    }

    struct TestBlobInfo {
        pairs: Vec<SliverPair>,
        metadata: VerifiedBlobMetadataWithId,
        config: Arc<EncodingConfig>,
    }

    impl TestBlobInfo {
        fn new() -> Self {
            let config = walrus_core::test_utils::encoding_config();

            let blob_data: Vec<_> = (0..255).chain(0..255).collect();
            let (pairs, metadata) = config
                .get_for_type(EncodingType::RS2)
                .encode_with_metadata(blob_data)
                .expect("encoding succeeds");

            Self {
                pairs,
                metadata,
                config: config.into(),
            }
        }

        fn encoding_type(&self) -> EncodingType {
            self.metadata.metadata().encoding_type()
        }

        fn primary_sliver(&self, index: SliverIndex) -> PrimarySliver {
            self.pairs[usize::from(index.get())].primary.clone()
        }
    }

    fn arbitrary_request() -> RecoverySymbolRequest {
        RecoverySymbolRequest {
            blob_id: walrus_core::test_utils::blob_id_from_u64(7),
            source_sliver: Arc::new(walrus_core::test_utils::sliver()),
            target_pair_index: SliverPairIndex(0),
            encoding_type: EncodingType::RS2,
        }
    }

    #[tokio::test]
    #[should_panic]
    async fn service_must_be_polled_rayon() {
        let mut service = symbol_service(
            walrus_core::test_utils::encoding_config().into(),
            ThreadPoolType::Rayon,
        );
        let _ = service.call(arbitrary_request()).await;
    }

    #[tokio::test]
    #[should_panic]
    async fn service_must_be_polled_tokio() {
        let mut service = symbol_service(
            walrus_core::test_utils::encoding_config().into(),
            ThreadPoolType::Tokio,
        );
        let _ = service.call(arbitrary_request()).await;
    }

    async_param_test! {
        result_is_equivalent_to_recovery_symbol_method -> TestResult: [
            #[cfg(not(msim))]
            use_rayon: (ThreadPoolType::Rayon),
            use_tokio: (ThreadPoolType::Tokio),
        ]
    }
    async fn result_is_equivalent_to_recovery_symbol_method(
        pool_type: ThreadPoolType,
    ) -> TestResult {
        let blob_info = TestBlobInfo::new();
        let n_shards = blob_info.config.n_shards();

        let source_id = SliverId::Primary(SliverIndex(0));
        let target_id = SliverId::Secondary(SliverIndex(0));
        let target_pair_index = target_id.pair_index(n_shards);

        let sliver = blob_info.primary_sliver(source_id.index());

        let expected_recovery_symbol = GeneralRecoverySymbol::from_recovery_symbol(
            sliver.recovery_symbol_for_sliver(
                target_pair_index,
                &blob_info.config.get_for_type(blob_info.encoding_type()),
            )?,
            target_id.index(),
        );

        let mut service = symbol_service(blob_info.config.clone(), pool_type);

        let service = service.ready().now_or_never().unwrap()?;
        let response = service
            .call(RecoverySymbolRequest {
                blob_id: *blob_info.metadata.blob_id(),
                source_sliver: Arc::new(sliver.into()),
                target_pair_index,
                encoding_type: blob_info.encoding_type(),
            })
            .await?;

        assert_eq!(response, expected_recovery_symbol);

        Ok(())
    }

    async_param_test! {
        recovery_symbol_using_cached_proof_is_equivalent_to_recovery_symbol_method -> TestResult: [
            #[cfg(not(msim))]
            use_rayon: (ThreadPoolType::Rayon),
            use_tokio: (ThreadPoolType::Tokio),
        ]
    }
    async fn recovery_symbol_using_cached_proof_is_equivalent_to_recovery_symbol_method(
        pool_type: ThreadPoolType,
    ) -> TestResult {
        let blob_info = TestBlobInfo::new();
        let n_shards = blob_info.config.n_shards();

        let source_id = SliverId::Primary(SliverIndex(0));
        let first_target_id = SliverId::Secondary(SliverIndex(0));
        let target_id = SliverId::Secondary(SliverIndex(1));

        let sliver = blob_info.primary_sliver(source_id.index());

        let expected_recovery_symbol = GeneralRecoverySymbol::from_recovery_symbol(
            sliver.recovery_symbol_for_sliver(
                target_id.pair_index(n_shards),
                &blob_info.config.get_for_type(blob_info.encoding_type()),
            )?,
            target_id.index(),
        );

        let initial_request = RecoverySymbolRequest {
            blob_id: *blob_info.metadata.blob_id(),
            source_sliver: Arc::new(sliver.into()),
            target_pair_index: first_target_id.pair_index(n_shards),
            encoding_type: blob_info.encoding_type(),
        };

        let symbols = symbol_service(blob_info.config.clone(), pool_type)
            .call_all(stream::iter([
                initial_request.clone(),
                RecoverySymbolRequest {
                    target_pair_index: target_id.pair_index(n_shards),
                    ..initial_request
                },
            ]))
            .collect::<Result<Vec<_>, _>>()
            .await?;

        assert_eq!(symbols[1], expected_recovery_symbol);

        Ok(())
    }

    async_param_test! {
        recovery_symbol_for_different_sliver_uses_different_proof -> TestResult: [
            #[cfg(not(msim))]
            use_rayon: (ThreadPoolType::Rayon),
            use_tokio: (ThreadPoolType::Tokio),
        ]
    }
    async fn recovery_symbol_for_different_sliver_uses_different_proof(
        pool_type: ThreadPoolType,
    ) -> TestResult {
        let blob_info = TestBlobInfo::new();
        let n_shards = blob_info.config.n_shards();

        let first_source_id = SliverId::Primary(SliverIndex(0));
        let second_source_id = SliverId::Primary(SliverIndex(2));
        let target_id = SliverId::Secondary(SliverIndex(0));

        let first_sliver = blob_info.primary_sliver(first_source_id.index());
        let second_sliver = blob_info.primary_sliver(second_source_id.index());

        let expected_recovery_symbol = GeneralRecoverySymbol::from_recovery_symbol(
            second_sliver.recovery_symbol_for_sliver(
                target_id.pair_index(n_shards),
                &blob_info.config.get_for_type(blob_info.encoding_type()),
            )?,
            target_id.index(),
        );

        let initial_request = RecoverySymbolRequest {
            blob_id: *blob_info.metadata.blob_id(),
            source_sliver: Arc::new(first_sliver.into()),
            target_pair_index: target_id.pair_index(n_shards),
            encoding_type: blob_info.encoding_type(),
        };

        let symbols = symbol_service(blob_info.config.clone(), pool_type)
            .call_all(stream::iter([
                initial_request.clone(),
                RecoverySymbolRequest {
                    source_sliver: Arc::new(second_sliver.into()),
                    ..initial_request
                },
            ]))
            .collect::<Result<Vec<_>, _>>()
            .await?;

        assert_eq!(symbols[1], expected_recovery_symbol);

        Ok(())
    }

    fn symbol_service_with_mode(
        config: Arc<EncodingConfig>,
        mode: RecoveryComputeReuseMode,
        n_threads: usize,
    ) -> RecoverySymbolService {
        let mut builder = ThreadPoolBuilder::default();
        builder.rayon(RayonThreadPool::new(
            RayonThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .expect("rayon pool")
                .into(),
        ));
        builder.max_concurrent(Some(64));
        RecoverySymbolService::new(64, config, builder.build_bounded(), &Registry::default())
            .with_compute_reuse_mode(mode)
    }

    #[tokio::test]
    async fn b1_1_and_b1_2_byte_exact_primary_and_secondary() -> TestResult {
        let blob_info = TestBlobInfo::new();
        let n_shards = blob_info.config.n_shards();
        let enc = blob_info.config.get_for_type(blob_info.encoding_type());
        let p_sliver = Arc::new(Sliver::Primary(
            blob_info.pairs[0].primary.clone(),
        ));
        let s_sliver = Arc::new(Sliver::Secondary(
            blob_info.pairs[0].secondary.clone(),
        ));
        let k_p = enc.n_source_symbols::<Primary>().get();
        let k_s = enc.n_source_symbols::<Secondary>().get();
        let last_shard = n_shards.get() - 1;

        for mode in [
            RecoveryComputeReuseMode::InFlightCoalescingB1_1,
            RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: 1024 * 1024,
                ttl_ms: 500,
            },
        ] {
            let svc = symbol_service_with_mode(blob_info.config.clone(), mode, 2);
            for (src_sliver, is_primary_src, targets) in [
                (Arc::clone(&p_sliver), true, vec![0u16, k_p.min(last_shard), last_shard]),
                (Arc::clone(&s_sliver), false, vec![0u16, k_s.min(last_shard), last_shard]),
            ] {
                for tidx in targets {
                    let target_id = SliverIndex(tidx);
                    let target_pair = if is_primary_src {
                        target_id.to_pair_index::<Secondary>(n_shards)
                    } else {
                        target_id.to_pair_index::<Primary>(n_shards)
                    };
                    let expected = match src_sliver.as_ref() {
                        Sliver::Primary(p) => GeneralRecoverySymbol::from_recovery_symbol(
                            p.recovery_symbol_for_sliver(target_pair, &enc)?,
                            target_id,
                        ),
                        Sliver::Secondary(s) => GeneralRecoverySymbol::from_recovery_symbol(
                            s.recovery_symbol_for_sliver(target_pair, &enc)?,
                            target_id,
                        ),
                    };
                    let mut h = svc.clone();
                    let actual = h
                        .ready()
                        .await?
                        .call(RecoverySymbolRequest {
                            blob_id: *blob_info.metadata.blob_id(),
                            source_sliver: Arc::clone(&src_sliver),
                            target_pair_index: target_pair,
                            encoding_type: blob_info.encoding_type(),
                        })
                        .await?;
                    assert_eq!(actual, expected, "mismatch mode={mode:?} tidx={tidx}");
                }
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn b1_1_coalesces_concurrent_cold_orig_and_derived_into_single_encode() -> TestResult {
        let enc_cfg = Arc::new(EncodingConfig::new(std::num::NonZeroU16::new(64).expect("nz")));
        let enc = enc_cfg.get_for_type(EncodingType::RS2);
        let data: Vec<u8> = (0..128 * 1024).map(|i| (i % 251) as u8).collect();
        let (pairs, meta) = enc.encode_with_metadata(data)?;
        let p_sliver = Arc::new(Sliver::Primary(pairs[0].primary.clone()));
        let n_shards = enc_cfg.n_shards();

        // Single-thread pool guarantees queueing overlap across all 16 simultaneous calls.
        let svc = symbol_service_with_mode(
            enc_cfg.clone(),
            RecoveryComputeReuseMode::InFlightCoalescingB1_1,
            1,
        );
        let stats = svc.compute_reuse_stats();

        let targets: Vec<u16> = (0..16)
            .map(|i| if i == 0 { 0u16 } else { (pairs[0].primary.symbols.len() + i - 1) as u16 })
            .collect();
        let mut futs = Vec::new();
        for &tidx in &targets {
            let mut h = svc.clone();
            let src = Arc::clone(&p_sliver);
            let target_pair = SliverIndex(tidx).to_pair_index::<Secondary>(n_shards);
            let bid = *meta.blob_id();
            futs.push(async move {
                h.ready()
                    .await
                    .expect("ready")
                    .call(RecoverySymbolRequest {
                        blob_id: bid,
                        source_sliver: src,
                        target_pair_index: target_pair,
                        encoding_type: EncodingType::RS2,
                    })
                    .await
                    .expect("serve")
            });
        }
        let results = futures::future::join_all(futs).await;
        for (res, &tidx) in results.iter().zip(&targets) {
            let target_pair = SliverIndex(tidx).to_pair_index::<Secondary>(n_shards);
            let expected = GeneralRecoverySymbol::from_recovery_symbol(
                pairs[0].primary.recovery_symbol_for_sliver(target_pair, &enc)?,
                SliverIndex(tidx),
            );
            assert_eq!(res, &expected);
        }
        assert_eq!(stats.encode_calls.load(Ordering::Relaxed), 1);
        assert_eq!(stats.merkle_build_calls.load(Ordering::Relaxed), 1);
        assert!(stats.coalesced_followers.load(Ordering::Relaxed) >= 1);
        Ok(())
    }

    #[tokio::test]
    async fn b1_1_preserves_warm_original_fast_path() -> TestResult {
        let blob_info = TestBlobInfo::new();
        let n_shards = blob_info.config.n_shards();
        let p_sliver = Arc::new(Sliver::Primary(blob_info.pairs[0].primary.clone()));
        let svc = symbol_service_with_mode(
            blob_info.config.clone(),
            RecoveryComputeReuseMode::InFlightCoalescingB1_1,
            2,
        );
        let stats = svc.compute_reuse_stats();
        let orig_pair = SliverIndex(0).to_pair_index::<Secondary>(n_shards);
        let req = RecoverySymbolRequest {
            blob_id: *blob_info.metadata.blob_id(),
            source_sliver: p_sliver,
            target_pair_index: orig_pair,
            encoding_type: blob_info.encoding_type(),
        };
        let _ = svc.clone().ready().await?.call(req.clone()).await?;
        assert_eq!(stats.encode_calls.load(Ordering::Relaxed), 1);
        let _ = svc.clone().ready().await?.call(req).await?;
        assert_eq!(stats.encode_calls.load(Ordering::Relaxed), 1);
        assert_eq!(stats.orig_warm_fast_hits.load(Ordering::Relaxed), 1);
        Ok(())
    }

    #[tokio::test]
    async fn b1_1_leader_cancellation_still_completes_followers() -> TestResult {
        let enc_cfg = Arc::new(EncodingConfig::new(std::num::NonZeroU16::new(64).expect("nz")));
        let enc = enc_cfg.get_for_type(EncodingType::RS2);
        let data: Vec<u8> = (0..128 * 1024).map(|i| (i % 253) as u8).collect();
        let (pairs, meta) = enc.encode_with_metadata(data)?;
        let p_sliver = Arc::new(Sliver::Primary(pairs[0].primary.clone()));
        let n_shards = enc_cfg.n_shards();
        let base_derived = pairs[0].primary.symbols.len();

        let svc = symbol_service_with_mode(
            enc_cfg.clone(),
            RecoveryComputeReuseMode::InFlightCoalescingB1_1,
            1,
        );

        let mut leader_handle = svc.clone();
        let leader_fut = leader_handle.ready().await?.call(RecoverySymbolRequest {
            blob_id: *meta.blob_id(),
            source_sliver: Arc::clone(&p_sliver),
            target_pair_index: SliverIndex(base_derived as u16).to_pair_index::<Secondary>(n_shards),
            encoding_type: EncodingType::RS2,
        });

        let mut follower_futs = Vec::new();
        for i in 1..=4usize {
            let mut h = svc.clone();
            let tidx = (base_derived + i) as u16;
            let tp = SliverIndex(tidx).to_pair_index::<Secondary>(n_shards);
            let f = h.ready().await?.call(RecoverySymbolRequest {
                blob_id: *meta.blob_id(),
                source_sliver: Arc::clone(&p_sliver),
                target_pair_index: tp,
                encoding_type: EncodingType::RS2,
            });
            follower_futs.push((tidx, f));
        }

        // Drop leader future immediately; followers must still finish with exact results.
        drop(leader_fut);

        for (tidx, f) in follower_futs {
            let sym = tokio::time::timeout(Duration::from_secs(5), f)
                .await
                .expect("follower must not hang")?;
            let tp = SliverIndex(tidx).to_pair_index::<Secondary>(n_shards);
            let expected = GeneralRecoverySymbol::from_recovery_symbol(
                pairs[0].primary.recovery_symbol_for_sliver(tp, &enc)?,
                SliverIndex(tidx),
            );
            assert_eq!(sym, expected);
        }
        Ok(())
    }

    #[tokio::test]
    async fn b1_1_error_propagates_and_cleans_inflight_map() -> TestResult {
        let blob_info = TestBlobInfo::new();
        let n_shards = blob_info.config.n_shards();
        let enc = blob_info.config.get_for_type(blob_info.encoding_type());
        let valid_p = Arc::new(Sliver::Primary(blob_info.pairs[0].primary.clone()));
        // Construct a malformed primary sliver with mismatched symbol count/size so encoding fails.
        let bad_p = Arc::new(Sliver::Primary(SliverData::<Primary>::new(
            vec![0u8; 3],
            std::num::NonZeroU16::new(3).expect("nz"),
            SliverIndex(0),
        )));

        let svc = symbol_service_with_mode(
            blob_info.config.clone(),
            RecoveryComputeReuseMode::InFlightCoalescingB1_1,
            1,
        );
        let tp0 = SliverIndex(0).to_pair_index::<Secondary>(n_shards);
        let tp1 = SliverIndex(n_shards.get() - 1).to_pair_index::<Secondary>(n_shards);
        let bid = *blob_info.metadata.blob_id();

        let mut h1 = svc.clone();
        let mut h2 = svc.clone();
        let f1 = h1.ready().await?.call(RecoverySymbolRequest {
            blob_id: bid,
            source_sliver: Arc::clone(&bad_p),
            target_pair_index: tp0,
            encoding_type: blob_info.encoding_type(),
        });
        let f2 = h2.ready().await?.call(RecoverySymbolRequest {
            blob_id: bid,
            source_sliver: Arc::clone(&bad_p),
            target_pair_index: tp1,
            encoding_type: blob_info.encoding_type(),
        });
        let (r1, r2) = tokio::join!(f1, f2);
        assert!(r1.is_err(), "leader must return error");
        assert!(r2.is_err(), "follower must receive propagated error");

        // Subsequent valid request on the exact same key must succeed (no stuck in-flight entry).
        let ok_sym = svc
            .clone()
            .ready()
            .await?
            .call(RecoverySymbolRequest {
                blob_id: bid,
                source_sliver: valid_p,
                target_pair_index: tp1,
                encoding_type: blob_info.encoding_type(),
            })
            .await?;
        let expected = GeneralRecoverySymbol::from_recovery_symbol(
            blob_info.pairs[0].primary.recovery_symbol_for_sliver(tp1, &enc)?,
            SliverIndex(n_shards.get() - 1),
        );
        assert_eq!(ok_sym, expected);
        Ok(())
    }

    #[tokio::test]
    async fn b1_2_fixed_ttl_expiry_and_byte_capacity_eviction() -> TestResult {
        let enc_cfg = Arc::new(EncodingConfig::new(std::num::NonZeroU16::new(64).expect("nz")));
        let enc = enc_cfg.get_for_type(EncodingType::RS2);
        let data: Vec<u8> = (0..128 * 1024).map(|i| (i % 241) as u8).collect();
        let (pairs, meta) = enc.encode_with_metadata(data)?;
        let n_shards = enc_cfg.n_shards();
        let derived_idx = pairs[0].primary.symbols.len() as u16;
        let orig_tp = SliverIndex(0).to_pair_index::<Secondary>(n_shards);
        let derived_tp = SliverIndex(derived_idx).to_pair_index::<Secondary>(n_shards);
        let bid = *meta.blob_id();

        // 1. Fixed TTL test (ttl_ms = 60): cold original populates expanded cache -> derived hits.
        let svc_ttl = symbol_service_with_mode(
            enc_cfg.clone(),
            RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: 10 * 1024 * 1024,
                ttl_ms: 60,
            },
            2,
        );
        let st_ttl = svc_ttl.compute_reuse_stats();
        let p0 = Arc::new(Sliver::Primary(pairs[0].primary.clone()));

        let _ = svc_ttl
            .clone()
            .ready()
            .await?
            .call(RecoverySymbolRequest {
                blob_id: bid,
                source_sliver: Arc::clone(&p0),
                target_pair_index: orig_tp,
                encoding_type: EncodingType::RS2,
            })
            .await?;
        assert_eq!(st_ttl.encode_calls.load(Ordering::Relaxed), 1);

        // Derived hits without re-encoding within TTL.
        let _ = svc_ttl
            .clone()
            .ready()
            .await?
            .call(RecoverySymbolRequest {
                blob_id: bid,
                source_sliver: Arc::clone(&p0),
                target_pair_index: derived_tp,
                encoding_type: EncodingType::RS2,
            })
            .await?;
        assert_eq!(st_ttl.encode_calls.load(Ordering::Relaxed), 1);
        assert_eq!(st_ttl.expanded_cache_hits.load(Ordering::Relaxed), 1);

        // Wait past fixed TTL while poking at 35ms (TTI would stay alive; fixed TTL must expire).
        tokio::time::sleep(Duration::from_millis(35)).await;
        let _ = svc_ttl
            .clone()
            .ready()
            .await?
            .call(RecoverySymbolRequest {
                blob_id: bid,
                source_sliver: Arc::clone(&p0),
                target_pair_index: derived_tp,
                encoding_type: EncodingType::RS2,
            })
            .await?;
        tokio::time::sleep(Duration::from_millis(45)).await;
        svc_ttl.flush_expanded_cache_metrics();
        let _ = svc_ttl
            .clone()
            .ready()
            .await?
            .call(RecoverySymbolRequest {
                blob_id: bid,
                source_sliver: Arc::clone(&p0),
                target_pair_index: derived_tp,
                encoding_type: EncodingType::RS2,
            })
            .await?;
        svc_ttl.flush_expanded_cache_metrics();
        assert_eq!(st_ttl.encode_calls.load(Ordering::Relaxed), 2);
        assert!(
            st_ttl.expanded_cache_evictions_expired.load(Ordering::Relaxed) >= 1,
            "fixed TTL must expire entry despite intermediate hit"
        );

        // 2. Tight capacity eviction test: max_bytes fits < 2 expanded entries.
        let single_expanded_bytes = pairs[0].primary.recovery_symbols(&enc)?.data().len() as u64;
        let svc_cap = symbol_service_with_mode(
            enc_cfg,
            RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: single_expanded_bytes + 1,
                ttl_ms: 5_000,
            },
            2,
        );
        let st_cap = svc_cap.compute_reuse_stats();
        for i in 0..4usize {
            let src = Arc::new(Sliver::Primary(pairs[i].primary.clone()));
            let _ = svc_cap
                .clone()
                .ready()
                .await?
                .call(RecoverySymbolRequest {
                    blob_id: bid,
                    source_sliver: src,
                    target_pair_index: derived_tp,
                    encoding_type: EncodingType::RS2,
                })
                .await?;
            svc_cap.flush_expanded_cache_metrics();
        }
        assert!(
            st_cap.expanded_cache_evictions_capacity.load(Ordering::Relaxed) >= 1,
            "tight max_bytes cap must trigger capacity eviction"
        );
        Ok(())
    }
}
