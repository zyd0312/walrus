// Copyright (c) Walrus Foundation
// SPDX-License-Identifier: Apache-2.0

use std::{
    marker::PhantomData,
    sync::Arc,
    task::{self, Context, Poll},
};

use fastcrypto::hash::Blake2b256;
use futures::{FutureExt as _, future::BoxFuture};
use moka::sync::Cache;
use prometheus::IntCounter;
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

    /// Clears the recovery symbol Merkle cache and processes pending invalidations for tests.
    #[cfg(any(test, feature = "test-utils"))]
    #[allow(dead_code)]
    pub(crate) fn clear_cache_for_test(&self) {
        self.cache.invalidate_all();
        self.cache.run_pending_tasks();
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

        match req.source_sliver.r#type() {
            Axis::Primary => self.get_recovery_symbol(
                cache_key.clone(),
                SharedSliverData::<Primary>::new(req.source_sliver),
                req.target_pair_index,
                &config,
                arrival_ts_us,
                exec_start_ts_us,
                exec_start,
            ),
            Axis::Secondary => self.get_recovery_symbol(
                cache_key.clone(),
                SharedSliverData::<Secondary>::new(req.source_sliver),
                req.target_pair_index,
                &config,
                arrival_ts_us,
                exec_start_ts_us,
                exec_start,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn get_recovery_symbol<T: EncodingAxis>(
        &self,
        cache_key: CacheKey,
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
        ) = if is_source_target {
            let symbol_bytes = sliver_ref.symbols[target_sliver_index.as_usize()].to_vec();
            let symbol_len = symbol_bytes.len();
            let sliver_index = sliver_ref.index;
            let decoding_symbol =
                DecodingSymbol::<T::OrthogonalAxis>::new(sliver_index.get(), symbol_bytes);

            let (proof, cache_state, merkle_build_calls, enc_us, mrk_us, extract_us) = self
                .proof_from_cache_or_build(cache_key, target_sliver_index.as_usize(), move || {
                    let t_enc = std::time::Instant::now();
                    let rs = sliver.as_ref().recovery_symbols(config)?;
                    Ok((rs, t_enc.elapsed().as_micros() as u64))
                })?;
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
            let decoding_symbol = recovery_symbols
                .decoding_symbol_at(target_sliver_index.as_usize(), sliver_ref.index.into())
                .expect("we have exactly `n_shards` symbols and the bound was checked");
            let symbol_len = decoding_symbol.data.len();

            let (proof, cache_state, merkle_build_calls, _unused_enc, mrk_us, extract_us) = self
                .proof_from_cache_or_build(cache_key, target_sliver_index.as_usize(), move || {
                    Ok((recovery_symbols, enc_us))
                })?;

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

        async move {
            thread_pool
                .call(move || this.handle_request_and_cache(req, arrival_ts_us))
                .map(thread_pool::unwrap_or_resume_panic)
                .await
        }
        .boxed()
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
}
