// Copyright (c) Walrus Foundation
// SPDX-License-Identifier: Apache-2.0

//! Phase 2A-3 Stage 1 paired evaluation harness for `B0` vs `B1.1` vs `B1.2`.
//!
//! Evaluates:
//! - `B0`: Original Walrus (`MerkleTree` cache only).
//! - `B1.1`: Pre-threadpool same-source in-flight coalescing only.
//! - `B1.2`: Capacity-bounded fixed-TTL expanded-symbol cache only (`TTL in {50,200,500,1000}ms`,
//!   plus tight `256 KiB` capacity-eviction anchor).
//!
//! All timing and open-loop foreground QoS runs execute with JSONL tracing **OFF** and collect
//! exact internal metrics from `ComputeReuseStats` atomic counters.
//!
//! Three distinct evaluation regimes are reported separately:
//! - Regime A (`run_phase2a3_regime_a_fixed_work`): Fixed recovery work, idle FG, 10 paired rounds.
//! - Regime B (`run_phase2a3_regime_bc_fg_qos`): Fixed 2.0s / 1,000-FG open-loop window.
//! - Regime C (`run_phase2a3_regime_bc_fg_qos`): Fixed paced recovery arrival rate (equal waves).

use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufWriter, Write},
    num::NonZeroU16,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use futures::future::join_all;
use rand::{Rng, RngCore, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::ThreadPoolBuilder as RayonThreadPoolBuilder;
use sui_types::base_types::ObjectID;
use tower::{Service, ServiceExt as _, util::BoxCloneService};
use walrus_core::{
    EncodingType,
    PublicKey,
    ShardIndex,
    Sliver,
    SliverIndex,
    SliverPairIndex,
    SliverType,
    SymbolId,
    encoding::{EncodingConfig, EncodingFactory as _, Primary, Secondary, SliverPair},
    keys::{NetworkKeyPair, ProtocolKeyPair},
    metadata::VerifiedBlobMetadataWithId,
};
use walrus_sdk::active_committees::ActiveCommittees;
use walrus_storage_node_client::{SymbolIdFilter, error::ClientBuildError};
use walrus_sui::types::{Committee, NetworkAddress, StorageNode as SuiStorageNode};
use walrus_utils::metrics::Registry;

use super::{
    committee::{
        CommitteeLookupService,
        CommitteeService,
        NodeServiceFactory,
        committee_service::NodeCommitteeService,
        node_service::{NodeServiceError, Request, Response},
    },
    config::CommitteeServiceConfig,
    recovery_symbol_service::{
        ComputeReuseStats,
        RecoveryComputeReuseMode,
        RecoverySymbolRequest,
        RecoverySymbolService,
    },
    recovery_trace,
    thread_pool::{RayonThreadPool, ThreadPoolBuilder},
};

const MIB: u64 = 1024 * 1024;
const N_SHARDS: u16 = 1000;
const N_NODES: usize = 100;
const OUT_BASE: &str = "/home/zzzz/blockchain/mysten/experiments/phase2a3/results";
const HARNESS_SCOPE: &str = "in_process_component_sim";
const FAULT_MODEL: &str = "unavailable_missing_pairs";
const RTT_MECHANISM: &str = "calibrated_rtt_inject";
const BASE_SEED: u64 = 0x2026_1230_2A03;
const FG_TIMEOUT_MS: f64 = 200.0;
const FG_TARGET_RPS: u64 = 500;
const FG_INTERVAL_US: u64 = 2_000;
const FG_MIN_SAMPLES: usize = 1_000;
const FG_SCHEDULE_LEN: usize = 4_096;
const REGIME_A_REPS: usize = 10;
const REGIME_BC_REPS: usize = 3;
const EXP_CACHE_DEFAULT_MAX_BYTES: u64 = 4 * MIB;
const EXP_CACHE_TIGHT_MAX_BYTES: u64 = 256 * 1024;

#[derive(Clone, Copy, Debug)]
struct ArmSpec {
    label: &'static str,
    mode: RecoveryComputeReuseMode,
}

fn main_arms() -> Vec<ArmSpec> {
    vec![
        ArmSpec {
            label: "B0",
            mode: RecoveryComputeReuseMode::BaselineB0,
        },
        ArmSpec {
            label: "B1.1",
            mode: RecoveryComputeReuseMode::InFlightCoalescingB1_1,
        },
        ArmSpec {
            label: "B1.2_ttl50",
            mode: RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: EXP_CACHE_DEFAULT_MAX_BYTES,
                ttl_ms: 50,
            },
        },
        ArmSpec {
            label: "B1.2_ttl200",
            mode: RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: EXP_CACHE_DEFAULT_MAX_BYTES,
                ttl_ms: 200,
            },
        },
        ArmSpec {
            label: "B1.2_ttl500",
            mode: RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: EXP_CACHE_DEFAULT_MAX_BYTES,
                ttl_ms: 500,
            },
        },
        ArmSpec {
            label: "B1.2_ttl1000",
            mode: RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: EXP_CACHE_DEFAULT_MAX_BYTES,
                ttl_ms: 1000,
            },
        },
    ]
}

fn d7_arms_with_tight_cap() -> Vec<ArmSpec> {
    let mut arms = main_arms();
    arms.push(ArmSpec {
        label: "B1.2_ttl500_cap256k",
        mode: RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
            max_bytes: EXP_CACHE_TIGHT_MAX_BYTES,
            ttl_ms: 500,
        },
    });
    arms
}

fn contrast_arms() -> Vec<ArmSpec> {
    vec![
        ArmSpec {
            label: "B0",
            mode: RecoveryComputeReuseMode::BaselineB0,
        },
        ArmSpec {
            label: "B1.1",
            mode: RecoveryComputeReuseMode::InFlightCoalescingB1_1,
        },
        ArmSpec {
            label: "B1.2_ttl500",
            mode: RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: EXP_CACHE_DEFAULT_MAX_BYTES,
                ttl_ms: 500,
            },
        },
    ]
}

fn deterministic_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut buf = vec![0u8; len];
    rng.fill_bytes(&mut buf);
    buf
}

fn cpu_core_sec() -> f64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe {
        libc::getrusage(libc::RUSAGE_SELF, &mut usage);
    }
    (usage.ru_utime.tv_sec as f64 + usage.ru_utime.tv_usec as f64 * 1e-6)
        + (usage.ru_stime.tv_sec as f64 + usage.ru_stime.tv_usec as f64 * 1e-6)
}

fn peak_rss_mb() -> f64 {
    if let Ok(text) = fs::read_to_string("/proc/self/status") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: f64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.0);
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn percentile_ms(samples: &[f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = ((s.len() as f64 * p).ceil() as usize)
        .saturating_sub(1)
        .min(s.len() - 1);
    s[idx]
}

/// Deterministic per-node RTT model: baseline +/-10% heterogeneity + 5% slow tail (2x-3x).
fn node_rtt_ms(target_rtt_ms: u64, node_index: usize, seed: u64) -> f64 {
    if target_rtt_ms == 0 {
        return 0.0;
    }
    let mut rng = StdRng::seed_from_u64(seed ^ ((node_index as u64).wrapping_mul(0x9E37_79B9)));
    let base = target_rtt_ms as f64 * rng.gen_range(0.90..=1.10);
    if rng.gen_bool(0.05) {
        base * rng.gen_range(2.0..=3.0)
    } else {
        base
    }
}

#[derive(Debug)]
struct StaticLookupService(Arc<ActiveCommittees>);

#[async_trait::async_trait]
impl CommitteeLookupService for StaticLookupService {
    async fn get_active_committees(&self) -> Result<ActiveCommittees, anyhow::Error> {
        Ok((*self.0).clone())
    }
}

#[derive(Debug)]
struct InProcFactory {
    services: HashMap<PublicKey, BoxCloneService<Request, Response, NodeServiceError>>,
}

#[async_trait::async_trait]
impl NodeServiceFactory for InProcFactory {
    type Service = BoxCloneService<Request, Response, NodeServiceError>;

    async fn make_service(
        &mut self,
        info: &SuiStorageNode,
        _encoding_config: &Arc<EncodingConfig>,
    ) -> Result<Self::Service, ClientBuildError> {
        Ok(self
            .services
            .get(&info.public_key)
            .expect("service exists")
            .clone())
    }

    fn connect_timeout(&mut self, _timeout: Duration) {}
}

fn build_committee_100(seed: u64) -> (Committee, Arc<ActiveCommittees>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let per_node = (N_SHARDS as usize) / N_NODES;
    let mut members = Vec::with_capacity(N_NODES);
    for i in 0..N_NODES {
        let kp = ProtocolKeyPair::generate_with_rng(&mut rng);
        let nkp = NetworkKeyPair::generate_with_rng(&mut rng);
        let start = (i * per_node) as u16;
        let end = if i + 1 == N_NODES {
            N_SHARDS
        } else {
            ((i + 1) * per_node) as u16
        };
        members.push(SuiStorageNode {
            name: format!("helper-{i:02}"),
            node_id: ObjectID::random_from_rng(&mut rng),
            network_address: NetworkAddress(format!("127.0.0.1:{}", 14000 + i)),
            public_key: kp.public().clone(),
            next_epoch_public_key: None,
            network_public_key: nkp.public().clone(),
            metadata: ObjectID::random_from_rng(&mut rng),
            shard_ids: (start..end).map(ShardIndex).collect(),
        });
    }
    let nz = NonZeroU16::new(N_SHARDS).expect("nz");
    let current = Committee::new(members.clone(), 1, nz).expect("comm1");
    let prev = Committee::new(members, 0, nz).expect("comm0");
    let active = Arc::new(ActiveCommittees::new(current.clone(), Some(prev)));
    (current, active)
}

fn sample_missing_pairs(d: usize, layout: &str, seed: u64) -> Vec<u16> {
    let mut rng = StdRng::seed_from_u64(seed);
    match layout {
        "contiguous" => {
            let start = rng.gen_range(0..N_SHARDS) as usize;
            (0..d)
                .map(|offset| ((start + offset) % N_SHARDS as usize) as u16)
                .collect()
        }
        "scattered" => {
            let mut pool: Vec<u16> = (0..N_SHARDS).collect();
            pool.shuffle(&mut rng);
            let mut v = pool[..d].to_vec();
            v.sort_unstable();
            v
        }
        _ => panic!("unknown layout: {layout}"),
    }
}

#[derive(Clone, Debug, Default)]
struct AggReuseStats {
    requests_total: u64,
    encode_calls: u64,
    merkle_build_calls: u64,
    orig_warm_fast_hits: u64,
    coalesced_leaders: u64,
    coalesced_followers: u64,
    coalesced_max_batch: u64,
    expanded_cache_hits: u64,
    expanded_cache_inserts: u64,
    expanded_cache_evictions_capacity: u64,
    expanded_cache_evictions_expired: u64,
    expanded_cache_peak_bytes_sum: u64,
}

fn aggregate_stats(stats: &[Arc<ComputeReuseStats>]) -> AggReuseStats {
    let mut agg = AggReuseStats::default();
    for s in stats {
        agg.requests_total += s.requests_total.load(Ordering::Relaxed);
        agg.encode_calls += s.encode_calls.load(Ordering::Relaxed);
        agg.merkle_build_calls += s.merkle_build_calls.load(Ordering::Relaxed);
        agg.orig_warm_fast_hits += s.orig_warm_fast_hits.load(Ordering::Relaxed);
        agg.coalesced_leaders += s.coalesced_leaders.load(Ordering::Relaxed);
        agg.coalesced_followers += s.coalesced_followers.load(Ordering::Relaxed);
        agg.coalesced_max_batch = agg
            .coalesced_max_batch
            .max(s.coalesced_max_batch.load(Ordering::Relaxed));
        agg.expanded_cache_hits += s.expanded_cache_hits.load(Ordering::Relaxed);
        agg.expanded_cache_inserts += s.expanded_cache_inserts.load(Ordering::Relaxed);
        agg.expanded_cache_evictions_capacity +=
            s.expanded_cache_evictions_capacity.load(Ordering::Relaxed);
        agg.expanded_cache_evictions_expired +=
            s.expanded_cache_evictions_expired.load(Ordering::Relaxed);
        agg.expanded_cache_peak_bytes_sum += s.expanded_cache_peak_bytes.load(Ordering::Relaxed);
    }
    agg
}

#[allow(clippy::too_many_arguments)]
fn build_helpers_b1(
    committee: &Committee,
    enc_cfg: &Arc<EncodingConfig>,
    pairs: &Arc<Vec<SliverPair>>,
    target_rtt_ms: u64,
    rtt_seed: u64,
    missing_pairs: &Arc<HashSet<u16>>,
    mode: RecoveryComputeReuseMode,
    missing_syms_served: Arc<AtomicUsize>,
    self_target_syms_served: Arc<AtomicUsize>,
    max_cache_per_helper: u64,
) -> (
    HashMap<PublicKey, BoxCloneService<Request, Response, NodeServiceError>>,
    Vec<RecoverySymbolService>,
    Vec<Arc<ComputeReuseStats>>,
) {
    let shared_rayon = Arc::new(
        RayonThreadPoolBuilder::new()
            .num_threads(8)
            .thread_name(|i| format!("b1-worker-{i}"))
            .build()
            .expect("rayon pool"),
    );

    let mut services = HashMap::with_capacity(committee.members().len());
    let mut helper_rss = Vec::with_capacity(committee.members().len());
    let mut stats_list = Vec::with_capacity(committee.members().len());

    for (node_idx, member) in committee.members().iter().enumerate() {
        let mut builder = ThreadPoolBuilder::default();
        builder.rayon(RayonThreadPool::new(Arc::clone(&shared_rayon)));
        builder.max_concurrent(Some(64));
        let rss = RecoverySymbolService::new(
            max_cache_per_helper,
            Arc::clone(enc_cfg),
            builder.build_bounded(),
            &Registry::default(),
        )
        .with_helper_node_id(format!("helper-{node_idx:02}"))
        .with_request_origin("recovery")
        .with_compute_reuse_mode(mode);
        stats_list.push(rss.compute_reuse_stats());
        helper_rss.push(rss.clone());

        let pairs = Arc::clone(pairs);
        let shard_ids = member.shard_ids.clone();
        let enc_cfg = Arc::clone(enc_cfg);
        let missing_pairs = Arc::clone(missing_pairs);
        let missing_syms_served = Arc::clone(&missing_syms_served);
        let self_target_syms_served = Arc::clone(&self_target_syms_served);
        let node_delay_ms = node_rtt_ms(target_rtt_ms, node_idx, rtt_seed);

        let svc = tower::util::service_fn(move |req: Request| {
            let pairs = Arc::clone(&pairs);
            let rss = rss.clone();
            let shard_ids = shard_ids.clone();
            let enc_cfg = Arc::clone(&enc_cfg);
            let missing_pairs = Arc::clone(&missing_pairs);
            let missing_syms_served = Arc::clone(&missing_syms_served);
            let self_target_syms_served = Arc::clone(&self_target_syms_served);
            async move {
                match req {
                    Request::ListVerifiedRecoverySymbols {
                        filter,
                        metadata,
                        target_index,
                        target_type,
                    } => {
                        if node_delay_ms > 0.0 {
                            tokio::time::sleep(Duration::from_secs_f64(node_delay_ms * 0.5e-3))
                                .await;
                        }
                        let target_pair = if target_type == SliverType::Primary {
                            target_index.to_pair_index::<Primary>(enc_cfg.n_shards())
                        } else {
                            target_index.to_pair_index::<Secondary>(enc_cfg.n_shards())
                        };
                        let mut out = Vec::with_capacity(shard_ids.len());
                        for &sid in &shard_ids {
                            let pair_idx =
                                sid.to_pair_index(enc_cfg.n_shards(), metadata.blob_id());
                            if missing_pairs.contains(&pair_idx.0) {
                                continue;
                            }
                            let expected_sym_id = match target_type {
                                SliverType::Primary => SymbolId::new(
                                    target_index,
                                    pair_idx.to_sliver_index::<Secondary>(enc_cfg.n_shards()),
                                ),
                                SliverType::Secondary => SymbolId::new(
                                    pair_idx.to_sliver_index::<Primary>(enc_cfg.n_shards()),
                                    target_index,
                                ),
                            };
                            let requested = match filter.id_filter() {
                                SymbolIdFilter::Ids(ids) => ids.contains(&expected_sym_id),
                                SymbolIdFilter::Recovers {
                                    target_sliver,
                                    target_type: ft,
                                } => *target_sliver == target_index && *ft == target_type,
                            };
                            if !requested {
                                continue;
                            }
                            let source_sliver = if target_type == SliverType::Primary {
                                Arc::new(Sliver::Secondary(
                                    pairs[pair_idx.0 as usize].secondary.clone(),
                                ))
                            } else {
                                Arc::new(Sliver::Primary(
                                    pairs[pair_idx.0 as usize].primary.clone(),
                                ))
                            };
                            let mut s = rss.clone();
                            let sym = s
                                .ready()
                                .await
                                .expect("ready")
                                .call(RecoverySymbolRequest {
                                    blob_id: *metadata.blob_id(),
                                    source_sliver,
                                    encoding_type: EncodingType::RS2,
                                    target_pair_index: target_pair,
                                })
                                .await
                                .expect("rss call");
                            if filter.accepts(&sym) {
                                sym.verify(
                                    metadata.metadata(),
                                    &enc_cfg,
                                    target_index,
                                    target_type,
                                )
                                .expect("verify sym");
                                if missing_pairs.contains(&pair_idx.0) {
                                    missing_syms_served.fetch_add(1, Ordering::Relaxed);
                                }
                                if pair_idx == target_pair {
                                    self_target_syms_served.fetch_add(1, Ordering::Relaxed);
                                }
                                out.push(sym);
                            }
                        }
                        if node_delay_ms > 0.0 {
                            tokio::time::sleep(Duration::from_secs_f64(node_delay_ms * 0.5e-3))
                                .await;
                        }
                        Ok(Response::VerifiedRecoverySymbols(out))
                    }
                    other => panic!("unexpected request: {other:?}"),
                }
            }
        })
        .boxed_clone();
        services.insert(member.public_key.clone(), svc);
    }

    (services, helper_rss, stats_list)
}

#[derive(Clone, Debug)]
struct FgScheduleEntry {
    helper_idx: usize,
    pair_idx: usize,
    target_pair: SliverPairIndex,
    is_derived: bool,
}

fn build_fg_schedule(
    enc_cfg: &EncodingConfig,
    fg_pairs: &[SliverPair],
    len: usize,
    seed: u64,
    fg_profile: &str,
) -> Vec<FgScheduleEntry> {
    let mut rng = StdRng::seed_from_u64(seed);
    let n_shards = enc_cfg.n_shards().get() as usize;
    // Use the actual Primary sliver symbol length so original vs derived classification is exact.
    let source_len = fg_pairs[0].primary.symbols.len();
    assert!(source_len > 0 && source_len < n_shards);
    let derived_span = n_shards - source_len;

    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let helper_idx = rng.gen_range(0..N_NODES);
        let pair_idx = rng.gen_range(0..n_shards);
        let want_derived = match fg_profile {
            "derived_only" => true,
            "orig_only" => false,
            "mixed" => i % 2 == 0,
            other => panic!("unknown fg_profile: {other}"),
        };
        let target_sec_idx = if want_derived {
            source_len + rng.gen_range(0..derived_span)
        } else {
            rng.gen_range(0..source_len)
        };
        if want_derived {
            assert!(target_sec_idx >= source_len);
        } else {
            assert!(target_sec_idx < source_len);
        }
        let target_pair =
            SliverIndex(target_sec_idx as u16).to_pair_index::<Secondary>(enc_cfg.n_shards());
        out.push(FgScheduleEntry {
            helper_idx,
            pair_idx,
            target_pair,
            is_derived: want_derived,
        });
    }
    out
}

#[derive(Clone, Debug)]
struct FgSample {
    service_lat_ms: f64,
    e2e_lat_ms: f64,
    timed_out: bool,
}

#[derive(Clone, Debug, Default)]
struct FgSummary {
    actual_rps: f64,
    dispatched: usize,
    completed: usize,
    timeout_rate: f64,
    derived_count: usize,
    orig_count: usize,
    svc_p50_ms: f64,
    svc_p95_ms: f64,
    svc_p99_ms: f64,
    e2e_p50_ms: f64,
    e2e_p95_ms: f64,
    e2e_p99_ms: f64,
}

async fn run_open_loop_fg(
    helper_rss: Vec<RecoverySymbolService>,
    fg_pairs: Arc<Vec<SliverPair>>,
    fg_meta: Arc<VerifiedBlobMetadataWithId>,
    fg_schedule: Arc<Vec<FgScheduleEntry>>,
    min_samples: usize,
    interval_us: u64,
    fg_all_done: Arc<AtomicBool>,
) -> FgSummary {
    let fg_rss: Vec<RecoverySymbolService> = helper_rss
        .into_iter()
        .map(|s| s.with_request_origin("foreground"))
        .collect();
    let mut ticker = tokio::time::interval(Duration::from_micros(interval_us));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Burst);

    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(min_samples);
    let mut last_submit_at = t0;
    let mut derived_count = 0usize;
    let mut orig_count = 0usize;

    for seq in 0..min_samples {
        ticker.tick().await;
        let scheduled_at = t0 + Duration::from_micros(seq as u64 * interval_us);
        let actual_submit_at = Instant::now();
        last_submit_at = actual_submit_at;
        let entry = fg_schedule[seq % fg_schedule.len()].clone();
        if entry.is_derived {
            derived_count += 1;
        } else {
            orig_count += 1;
        }
        let mut svc = fg_rss[entry.helper_idx % fg_rss.len()].clone();
        let src_sliver = Arc::new(Sliver::Primary(fg_pairs[entry.pair_idx].primary.clone()));
        let blob_id = *fg_meta.blob_id();
        handles.push(tokio::spawn(async move {
            let fut = async move {
                svc.ready()
                    .await
                    .expect("fg ready")
                    .call(RecoverySymbolRequest {
                        blob_id,
                        source_sliver: src_sliver,
                        encoding_type: EncodingType::RS2,
                        target_pair_index: entry.target_pair,
                    })
                    .await
                    .expect("fg serve")
            };
            let res =
                tokio::time::timeout(Duration::from_secs_f64(FG_TIMEOUT_MS * 1e-3), fut).await;
            let done_at = Instant::now();
            FgSample {
                service_lat_ms: done_at
                    .saturating_duration_since(actual_submit_at)
                    .as_secs_f64()
                    * 1e3,
                e2e_lat_ms: done_at.saturating_duration_since(scheduled_at).as_secs_f64() * 1e3,
                timed_out: res.is_err(),
            }
        }));
    }

    let dispatch_span_sec = last_submit_at.saturating_duration_since(t0).as_secs_f64()
        + (interval_us as f64 * 1e-6);
    let mut samples = Vec::with_capacity(handles.len());
    for h in handles {
        samples.push(h.await.expect("fg task join"));
    }
    fg_all_done.store(true, Ordering::Release);

    let n = samples.len();
    let timeout_count = samples.iter().filter(|s| s.timed_out).count();
    let completed = n - timeout_count;
    let svc_ok: Vec<f64> = samples
        .iter()
        .filter(|s| !s.timed_out)
        .map(|s| s.service_lat_ms)
        .collect();
    let e2e_ok: Vec<f64> = samples
        .iter()
        .filter(|s| !s.timed_out)
        .map(|s| s.e2e_lat_ms)
        .collect();
    FgSummary {
        actual_rps: n as f64 / dispatch_span_sec.max(1e-6),
        dispatched: n,
        completed,
        timeout_rate: timeout_count as f64 / n as f64,
        derived_count,
        orig_count,
        svc_p50_ms: percentile_ms(&svc_ok, 0.50),
        svc_p95_ms: percentile_ms(&svc_ok, 0.95),
        svc_p99_ms: percentile_ms(&svc_ok, 0.99),
        e2e_p50_ms: percentile_ms(&e2e_ok, 0.50),
        e2e_p95_ms: percentile_ms(&e2e_ok, 0.95),
        e2e_p99_ms: percentile_ms(&e2e_ok, 0.99),
    }
}

fn build_tasks(missing_pairs: &[u16], mode: &str) -> Vec<(SliverPairIndex, SliverType)> {
    let mut tasks = Vec::with_capacity(missing_pairs.len() * 2);
    if mode == "multi_target_seq" {
        for &p in missing_pairs {
            tasks.push((SliverPairIndex(p), SliverType::Primary));
        }
        for &p in missing_pairs {
            tasks.push((SliverPairIndex(p), SliverType::Secondary));
        }
    } else {
        for &p in missing_pairs {
            tasks.push((SliverPairIndex(p), SliverType::Primary));
            tasks.push((SliverPairIndex(p), SliverType::Secondary));
        }
    }
    tasks
}

async fn execute_wave(
    cs: &Arc<NodeCommitteeService<BoxCloneService<Request, Response, NodeServiceError>>>,
    tasks: &[(SliverPairIndex, SliverType)],
    mode: &str,
    metadata: &Arc<VerifiedBlobMetadataWithId>,
    pairs: &Arc<Vec<SliverPair>>,
) -> usize {
    if mode == "multi_target_seq" {
        let mut total = 0usize;
        for &(pair_idx, sliver_type) in tasks {
            let rec = cs
                .recover_sliver(Arc::clone(metadata), pair_idx, sliver_type, 1)
                .await
                .expect("recover ok");
            match (&rec, sliver_type) {
                (Sliver::Primary(p), SliverType::Primary) => {
                    assert_eq!(p, &pairs[pair_idx.0 as usize].primary);
                    total += p.symbols.data().len();
                }
                (Sliver::Secondary(s), SliverType::Secondary) => {
                    assert_eq!(s, &pairs[pair_idx.0 as usize].secondary);
                    total += s.symbols.data().len();
                }
                _ => panic!("axis mismatch"),
            }
        }
        total
    } else {
        let futs: Vec<_> = tasks
            .iter()
            .map(|&(pair_idx, sliver_type)| {
                let cs = Arc::clone(cs);
                let metadata = Arc::clone(metadata);
                let pairs = Arc::clone(pairs);
                async move {
                    let rec = cs
                        .recover_sliver(metadata, pair_idx, sliver_type, 1)
                        .await
                        .expect("recover ok");
                    match (&rec, sliver_type) {
                        (Sliver::Primary(p), SliverType::Primary) => {
                            assert_eq!(p, &pairs[pair_idx.0 as usize].primary);
                            p.symbols.data().len()
                        }
                        (Sliver::Secondary(s), SliverType::Secondary) => {
                            assert_eq!(s, &pairs[pair_idx.0 as usize].secondary);
                            s.symbols.data().len()
                        }
                        _ => panic!("axis mismatch"),
                    }
                }
            })
            .collect();
        join_all(futs).await.into_iter().sum()
    }
}

fn clear_all_helpers(helpers: &[RecoverySymbolService]) {
    for h in helpers {
        h.flush_expanded_cache_metrics();
        h.clear_cache_for_test();
    }
}

/// Regime A: Fixed recovery work, idle FG, 10 paired rounds with arm-order rotation.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn run_phase2a3_regime_a_fixed_work() {
    recovery_trace::flush_and_disable();
    fs::create_dir_all(OUT_BASE).expect("results dir");
    let csv_path = PathBuf::from(OUT_BASE).join("regime_a_fixed_work.csv");
    let mut w = BufWriter::new(File::create(&csv_path).expect("create regime_a CSV"));
    writeln!(
        w,
        "harness_scope,fault_model,rtt_mechanism,blob_label,d,layout,rtt_target_ms,mode,rep,arm,seed,recovered_bytes,wall_ms,throughput_mibs,cpu_core_sec,peak_rss_mb,missing_syms_served,self_target_syms_served,helper_reqs,encode_calls,merkle_builds,orig_warm_hits,coalesced_leaders,coalesced_followers,coalesced_max_batch,exp_cache_hits,exp_cache_inserts,exp_evict_cap,exp_evict_exp,exp_peak_bytes_sum,mem_amp_vs_blob"
    )
    .expect("header");

    let enc_cfg = Arc::new(EncodingConfig::new(NonZeroU16::new(N_SHARDS).expect("nz")));
    let config = enc_cfg.get_for_type(EncodingType::RS2);
    let (committee, active) = build_committee_100(BASE_SEED);
    let data = deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ (10 * MIB));
    let (pairs, meta) = config.encode_with_metadata(data).expect("encode blob");
    let pairs = Arc::new(pairs);
    let meta = Arc::new(meta);

    let cells = [
        (1usize, 0u64, "single_target", false),
        (1usize, 50u64, "single_target", false),
        (7usize, 0u64, "multi_target_conc", true),
        (7usize, 50u64, "multi_target_conc", true),
        (7usize, 0u64, "multi_target_seq", true),
        (7usize, 50u64, "multi_target_seq", true),
    ];

    for (d, rtt_ms, mode, include_tight) in cells {
        let arms = if include_tight {
            d7_arms_with_tight_cap()
        } else {
            main_arms()
        };
        for rep in 0..REGIME_A_REPS {
            let seed = BASE_SEED
                ^ ((d as u64) << 24)
                ^ (rtt_ms << 12)
                ^ (if mode == "multi_target_seq" { 1 << 40 } else { 0 })
                ^ (rep as u64);
            let missing_pairs = sample_missing_pairs(d, "scattered", seed);
            let missing_set = Arc::new(missing_pairs.iter().copied().collect::<HashSet<u16>>());
            let tasks = build_tasks(&missing_pairs, mode);

            // Rotate arm order each round to neutralize thermal/order bias.
            for offset in 0..arms.len() {
                let arm = arms[(rep + offset) % arms.len()];
                let missing_syms = Arc::new(AtomicUsize::new(0));
                let self_syms = Arc::new(AtomicUsize::new(0));
                let (services, helpers, stats_list) = build_helpers_b1(
                    &committee,
                    &enc_cfg,
                    &pairs,
                    rtt_ms,
                    seed,
                    &missing_set,
                    arm.mode,
                    Arc::clone(&missing_syms),
                    Arc::clone(&self_syms),
                    64,
                );
                clear_all_helpers(&helpers);
                for h in &helpers {
                    h.reset_stats_for_test();
                }

                let cs = Arc::new(
                    NodeCommitteeService::builder()
                        .randomness(StdRng::seed_from_u64(seed ^ 0x5555))
                        .config(CommitteeServiceConfig {
                            experimental_sliver_recovery_additional_symbols: 0,
                            sliver_request_timeout: Duration::from_secs(30),
                            ..Default::default()
                        })
                        .build_with_factory(
                            StaticLookupService(Arc::clone(&active)),
                            InProcFactory { services },
                        )
                        .await
                        .expect("build cs"),
                );

                let cpu0 = cpu_core_sec();
                let wall0 = Instant::now();
                let bytes = execute_wave(&cs, &tasks, mode, &meta, &pairs).await;
                let wall_ms = wall0.elapsed().as_secs_f64() * 1e3;
                let cpu_sec = (cpu_core_sec() - cpu0).max(0.0);

                for h in &helpers {
                    h.flush_expanded_cache_metrics();
                }
                let agg = aggregate_stats(&stats_list);
                let miss_s = missing_syms.load(Ordering::Relaxed);
                let self_s = self_syms.load(Ordering::Relaxed);
                assert_eq!(miss_s, 0);
                assert_eq!(self_s, 0);
                let thr = (bytes as f64 / (1024.0 * 1024.0)) / (wall_ms / 1e3).max(1e-6);
                let rss = peak_rss_mb();
                let mem_amp = agg.expanded_cache_peak_bytes_sum as f64 / (10 * MIB) as f64;

                writeln!(
                    w,
                    "{HARNESS_SCOPE},{FAULT_MODEL},{RTT_MECHANISM},10MiB,{d},scattered,{rtt_ms},{mode},{rep},{},{seed:#x},{bytes},{wall_ms:.3},{thr:.3},{cpu_sec:.4},{rss:.1},{miss_s},{self_s},{},{},{},{},{},{},{},{},{},{},{},{},{mem_amp:.4}",
                    arm.label,
                    agg.requests_total,
                    agg.encode_calls,
                    agg.merkle_build_calls,
                    agg.orig_warm_fast_hits,
                    agg.coalesced_leaders,
                    agg.coalesced_followers,
                    agg.coalesced_max_batch,
                    agg.expanded_cache_hits,
                    agg.expanded_cache_inserts,
                    agg.expanded_cache_evictions_capacity,
                    agg.expanded_cache_evictions_expired,
                    agg.expanded_cache_peak_bytes_sum,
                )
                .expect("write regime_a row");
                w.flush().expect("flush");
            }
            println!("[regime-a] d={d} rtt={rtt_ms} {mode} rep={rep} done");
        }
    }
    println!("[regime-a] done -> {}", csv_path.display());
}

/// Regime B (fixed 2.0s / 1,000-FG window) & Regime C (fixed paced recovery arrival rate).
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn run_phase2a3_regime_bc_fg_qos() {
    recovery_trace::flush_and_disable();
    fs::create_dir_all(OUT_BASE).expect("results dir");
    let rb_path = PathBuf::from(OUT_BASE).join("regime_b_fixed_window.csv");
    let rc_path = PathBuf::from(OUT_BASE).join("regime_c_fixed_rate.csv");
    let mut wb = BufWriter::new(File::create(&rb_path).expect("create regime_b CSV"));
    let mut wc = BufWriter::new(File::create(&rc_path).expect("create regime_c CSV"));

    let header = "harness_scope,fault_model,rtt_mechanism,regime,blob_label,d,layout,rtt_target_ms,mode,fg_profile,rep,arm,seed,wave_period_ms,waves_completed,total_recovered_bytes,throughput_mibs,cpu_core_sec,encode_calls,merkle_builds,orig_warm_hits,coalesced_followers,exp_cache_hits,exp_evict_cap,exp_evict_exp,exp_peak_bytes_sum,fg_actual_rps,fg_dispatched,fg_completed,fg_derived_cnt,fg_orig_cnt,fg_timeout_rate,fg_svc_p50_ms,fg_svc_p95_ms,fg_svc_p99_ms,fg_e2e_p50_ms,fg_e2e_p95_ms,fg_e2e_p99_ms";
    writeln!(wb, "{header}").expect("header b");
    writeln!(wc, "{header}").expect("header c");

    let enc_cfg = Arc::new(EncodingConfig::new(NonZeroU16::new(N_SHARDS).expect("nz")));
    let config = enc_cfg.get_for_type(EncodingType::RS2);
    let (committee, active) = build_committee_100(BASE_SEED);

    let rec_data = deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ (10 * MIB));
    let (pairs, meta) = config.encode_with_metadata(rec_data).expect("encode rec");
    let pairs = Arc::new(pairs);
    let meta = Arc::new(meta);

    let fg_data = deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ 0xF0FE_0001);
    let (fg_pairs, fg_meta) = config.encode_with_metadata(fg_data).expect("encode fg");
    let fg_pairs = Arc::new(fg_pairs);
    let fg_meta = Arc::new(fg_meta);

    let fg_schedules: HashMap<&'static str, Arc<Vec<FgScheduleEntry>>> = [
        ("derived_only", "derived_only"),
        ("orig_only", "orig_only"),
        ("mixed", "mixed"),
    ]
    .into_iter()
    .map(|(k, p)| {
        (
            k,
            Arc::new(build_fg_schedule(
                &enc_cfg,
                &fg_pairs,
                FG_SCHEDULE_LEN,
                BASE_SEED ^ 0xF0FE_0002,
                p,
            )),
        )
    })
    .collect();

    // 1. No-recovery open-loop FG baselines for all 3 FG profiles (2 reps each).
    for &fg_prof in &["derived_only", "orig_only", "mixed"] {
        let sched = Arc::clone(fg_schedules.get(fg_prof).expect("sched"));
        for rep in 0..2usize {
            let empty = Arc::new(HashSet::<u16>::new());
            let miss = Arc::new(AtomicUsize::new(0));
            let self_s = Arc::new(AtomicUsize::new(0));
            let (_services, helpers, stats_list) = build_helpers_b1(
                &committee,
                &enc_cfg,
                &pairs,
                0,
                BASE_SEED ^ (rep as u64),
                &empty,
                RecoveryComputeReuseMode::BaselineB0,
                miss,
                self_s,
                64,
            );
            clear_all_helpers(&helpers);
            for h in &helpers {
                h.reset_stats_for_test();
            }
            let done = Arc::new(AtomicBool::new(false));
            let cpu0 = cpu_core_sec();
            let fg_sum = run_open_loop_fg(
                helpers,
                Arc::clone(&fg_pairs),
                Arc::clone(&fg_meta),
                Arc::clone(&sched),
                FG_MIN_SAMPLES,
                FG_INTERVAL_US,
                done,
            )
            .await;
            let cpu_sec = (cpu_core_sec() - cpu0).max(0.0);
            let agg = aggregate_stats(&stats_list);
            let line = format!(
                "{HARNESS_SCOPE},{FAULT_MODEL},{RTT_MECHANISM},baseline,10MiB,0,none,0,fg_baseline_no_recovery,{fg_prof},{rep},B0,{:#x},0,0,0,0.000,{cpu_sec:.4},{},{},{},{},{},{},{},{},{:.2},{},{},{},{},{:.4},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
                BASE_SEED ^ (rep as u64),
                agg.encode_calls,
                agg.merkle_build_calls,
                agg.orig_warm_fast_hits,
                agg.coalesced_followers,
                agg.expanded_cache_hits,
                agg.expanded_cache_evictions_capacity,
                agg.expanded_cache_evictions_expired,
                agg.expanded_cache_peak_bytes_sum,
                fg_sum.actual_rps,
                fg_sum.dispatched,
                fg_sum.completed,
                fg_sum.derived_count,
                fg_sum.orig_count,
                fg_sum.timeout_rate,
                fg_sum.svc_p50_ms,
                fg_sum.svc_p95_ms,
                fg_sum.svc_p99_ms,
                fg_sum.e2e_p50_ms,
                fg_sum.e2e_p95_ms,
                fg_sum.e2e_p99_ms,
            );
            writeln!(wb, "{line}").expect("wb baseline");
            writeln!(wc, "{line}").expect("wc baseline");
            wb.flush().expect("flush b");
            wc.flush().expect("flush c");
            println!(
                "[baseline] fg={fg_prof} r={rep}: svc_p99={:.2}ms e2e_p99={:.2}ms der={} orig={}",
                fg_sum.svc_p99_ms, fg_sum.e2e_p99_ms, fg_sum.derived_count, fg_sum.orig_count
            );
        }
    }

    // 2. Regime B: Fixed time window (2.0s / 1,000 FG @ 500 rps), continuous recovery waves.
    let rb_cells: Vec<(u64, &str, &str, usize, bool)> = vec![
        (0, "multi_target_conc", "derived_only", REGIME_BC_REPS, true),
        (50, "multi_target_conc", "derived_only", REGIME_BC_REPS, true),
        (0, "multi_target_seq", "derived_only", REGIME_BC_REPS, true),
        (0, "multi_target_conc", "orig_only", 2, false),
        (0, "multi_target_conc", "mixed", 2, false),
    ];
    for (rtt_ms, mode, fg_prof, reps, all_arms) in rb_cells {
        let arms = if all_arms { main_arms() } else { contrast_arms() };
        let sched = Arc::clone(fg_schedules.get(fg_prof).expect("sched"));
        for rep in 0..reps {
            let seed = BASE_SEED ^ 0xB000_0000 ^ (rtt_ms << 12) ^ (rep as u64);
            let missing_pairs = sample_missing_pairs(7, "scattered", seed);
            let missing_set = Arc::new(missing_pairs.iter().copied().collect::<HashSet<u16>>());
            let tasks = build_tasks(&missing_pairs, mode);
            for offset in 0..arms.len() {
                let arm = arms[(rep + offset) % arms.len()];
                let miss = Arc::new(AtomicUsize::new(0));
                let self_s = Arc::new(AtomicUsize::new(0));
                let (services, helpers, stats_list) = build_helpers_b1(
                    &committee,
                    &enc_cfg,
                    &pairs,
                    rtt_ms,
                    seed,
                    &missing_set,
                    arm.mode,
                    Arc::clone(&miss),
                    Arc::clone(&self_s),
                    64,
                );
                clear_all_helpers(&helpers);
                for h in &helpers {
                    h.reset_stats_for_test();
                }
                let cs = Arc::new(
                    NodeCommitteeService::builder()
                        .randomness(StdRng::seed_from_u64(seed ^ 0x5555))
                        .config(CommitteeServiceConfig {
                            experimental_sliver_recovery_additional_symbols: 0,
                            sliver_request_timeout: Duration::from_secs(30),
                            ..Default::default()
                        })
                        .build_with_factory(
                            StaticLookupService(Arc::clone(&active)),
                            InProcFactory { services },
                        )
                        .await
                        .expect("build cs"),
                );

                let fg_done = Arc::new(AtomicBool::new(false));
                let fg_h = tokio::spawn(run_open_loop_fg(
                    helpers.clone(),
                    Arc::clone(&fg_pairs),
                    Arc::clone(&fg_meta),
                    Arc::clone(&sched),
                    FG_MIN_SAMPLES,
                    FG_INTERVAL_US,
                    Arc::clone(&fg_done),
                ));

                let cpu0 = cpu_core_sec();
                let wall0 = Instant::now();
                let mut waves = 0usize;
                let mut total_bytes = 0usize;
                while !fg_done.load(Ordering::Acquire) {
                    clear_all_helpers(&helpers);
                    total_bytes += execute_wave(&cs, &tasks, mode, &meta, &pairs).await;
                    waves += 1;
                }
                let wall_sec = wall0.elapsed().as_secs_f64().max(1e-6);
                let cpu_sec = (cpu_core_sec() - cpu0).max(0.0);
                let fg_sum = fg_h.await.expect("fg join");
                for h in &helpers {
                    h.flush_expanded_cache_metrics();
                }
                let agg = aggregate_stats(&stats_list);
                assert_eq!(miss.load(Ordering::Relaxed), 0);
                assert_eq!(self_s.load(Ordering::Relaxed), 0);
                let thr = (total_bytes as f64 / (1024.0 * 1024.0)) / wall_sec;

                writeln!(
                    wb,
                    "{HARNESS_SCOPE},{FAULT_MODEL},{RTT_MECHANISM},regime_b_fixed_window,10MiB,7,scattered,{rtt_ms},{mode},{fg_prof},{rep},{},{seed:#x},0,{waves},{total_bytes},{thr:.3},{cpu_sec:.4},{},{},{},{},{},{},{},{},{:.2},{},{},{},{},{:.4},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
                    arm.label,
                    agg.encode_calls,
                    agg.merkle_build_calls,
                    agg.orig_warm_fast_hits,
                    agg.coalesced_followers,
                    agg.expanded_cache_hits,
                    agg.expanded_cache_evictions_capacity,
                    agg.expanded_cache_evictions_expired,
                    agg.expanded_cache_peak_bytes_sum,
                    fg_sum.actual_rps,
                    fg_sum.dispatched,
                    fg_sum.completed,
                    fg_sum.derived_count,
                    fg_sum.orig_count,
                    fg_sum.timeout_rate,
                    fg_sum.svc_p50_ms,
                    fg_sum.svc_p95_ms,
                    fg_sum.svc_p99_ms,
                    fg_sum.e2e_p50_ms,
                    fg_sum.e2e_p95_ms,
                    fg_sum.e2e_p99_ms,
                )
                .expect("write rb");
                wb.flush().expect("flush b");
            }
            println!("[regime-b] rtt={rtt_ms} {mode} fg={fg_prof} rep={rep} done");
        }
    }

    // 3. Regime C: Fixed paced recovery arrival rate (identical waves across all arms).
    let rc_cells: Vec<(u64, u64, usize, &str, usize, bool)> = vec![
        (0, 320, 6, "derived_only", REGIME_BC_REPS, true),
        (50, 420, 5, "derived_only", REGIME_BC_REPS, true),
        (0, 320, 6, "mixed", 2, false),
    ];
    for (rtt_ms, wave_period_ms, n_waves, fg_prof, reps, all_arms) in rc_cells {
        let arms = if all_arms { main_arms() } else { contrast_arms() };
        let sched = Arc::clone(fg_schedules.get(fg_prof).expect("sched"));
        for rep in 0..reps {
            let seed = BASE_SEED ^ 0xC000_0000 ^ (rtt_ms << 12) ^ (rep as u64);
            let missing_pairs = sample_missing_pairs(7, "scattered", seed);
            let missing_set = Arc::new(missing_pairs.iter().copied().collect::<HashSet<u16>>());
            let tasks = build_tasks(&missing_pairs, "multi_target_conc");
            for offset in 0..arms.len() {
                let arm = arms[(rep + offset) % arms.len()];
                let miss = Arc::new(AtomicUsize::new(0));
                let self_s = Arc::new(AtomicUsize::new(0));
                let (services, helpers, stats_list) = build_helpers_b1(
                    &committee,
                    &enc_cfg,
                    &pairs,
                    rtt_ms,
                    seed,
                    &missing_set,
                    arm.mode,
                    Arc::clone(&miss),
                    Arc::clone(&self_s),
                    64,
                );
                clear_all_helpers(&helpers);
                for h in &helpers {
                    h.reset_stats_for_test();
                }
                let cs = Arc::new(
                    NodeCommitteeService::builder()
                        .randomness(StdRng::seed_from_u64(seed ^ 0x5555))
                        .config(CommitteeServiceConfig {
                            experimental_sliver_recovery_additional_symbols: 0,
                            sliver_request_timeout: Duration::from_secs(30),
                            ..Default::default()
                        })
                        .build_with_factory(
                            StaticLookupService(Arc::clone(&active)),
                            InProcFactory { services },
                        )
                        .await
                        .expect("build cs"),
                );

                let fg_done = Arc::new(AtomicBool::new(false));
                let fg_h = tokio::spawn(run_open_loop_fg(
                    helpers.clone(),
                    Arc::clone(&fg_pairs),
                    Arc::clone(&fg_meta),
                    Arc::clone(&sched),
                    FG_MIN_SAMPLES,
                    FG_INTERVAL_US,
                    Arc::clone(&fg_done),
                ));

                let cpu0 = cpu_core_sec();
                let wall0 = Instant::now();
                let mut ticker = tokio::time::interval(Duration::from_millis(wave_period_ms));
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Burst);
                let mut total_bytes = 0usize;
                for _wave in 0..n_waves {
                    ticker.tick().await;
                    clear_all_helpers(&helpers);
                    total_bytes +=
                        execute_wave(&cs, &tasks, "multi_target_conc", &meta, &pairs).await;
                }
                let wall_sec = wall0.elapsed().as_secs_f64().max(1e-6);
                let cpu_sec = (cpu_core_sec() - cpu0).max(0.0);
                let fg_sum = fg_h.await.expect("fg join");
                for h in &helpers {
                    h.flush_expanded_cache_metrics();
                }
                let agg = aggregate_stats(&stats_list);
                assert_eq!(miss.load(Ordering::Relaxed), 0);
                assert_eq!(self_s.load(Ordering::Relaxed), 0);
                let thr = (total_bytes as f64 / (1024.0 * 1024.0)) / wall_sec;

                writeln!(
                    wc,
                    "{HARNESS_SCOPE},{FAULT_MODEL},{RTT_MECHANISM},regime_c_fixed_rate,10MiB,7,scattered,{rtt_ms},multi_target_conc,{fg_prof},{rep},{},{seed:#x},{wave_period_ms},{n_waves},{total_bytes},{thr:.3},{cpu_sec:.4},{},{},{},{},{},{},{},{},{:.2},{},{},{},{},{:.4},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
                    arm.label,
                    agg.encode_calls,
                    agg.merkle_build_calls,
                    agg.orig_warm_fast_hits,
                    agg.coalesced_followers,
                    agg.expanded_cache_hits,
                    agg.expanded_cache_evictions_capacity,
                    agg.expanded_cache_evictions_expired,
                    agg.expanded_cache_peak_bytes_sum,
                    fg_sum.actual_rps,
                    fg_sum.dispatched,
                    fg_sum.completed,
                    fg_sum.derived_count,
                    fg_sum.orig_count,
                    fg_sum.timeout_rate,
                    fg_sum.svc_p50_ms,
                    fg_sum.svc_p95_ms,
                    fg_sum.svc_p99_ms,
                    fg_sum.e2e_p50_ms,
                    fg_sum.e2e_p95_ms,
                    fg_sum.e2e_p99_ms,
                )
                .expect("write rc");
                wc.flush().expect("flush c");
            }
            println!("[regime-c] rtt={rtt_ms} period={wave_period_ms}ms n_waves={n_waves} fg={fg_prof} rep={rep} done");
        }
    }

    println!(
        "[phase2a3] done -> {} & {}",
        rb_path.display(),
        rc_path.display()
    );
}
