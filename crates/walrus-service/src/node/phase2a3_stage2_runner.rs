// Copyright (c) Walrus Foundation
// SPDX-License-Identifier: Apache-2.0

//! Phase 2A-3 Stage 2 benchmark runner:
//! 1. Exact global memory audit (settled resident vs configured cap, lazy-eviction backlog,
//!    in-flight expanded bytes, B1.1 table/waiter counts).
//! 2. Benefit boundary across `10 MiB` and `128 MiB` x `d in {1, 7, 22}` x `RTT in {0, 50} ms`
//!    (`B0`, `B1.1-v1`, `B1.1-v2`, `B1.2_ttl500`, `B1.2_ttl1000`, 10 paired rounds each).
//! 3. Four-arm mechanism ablation (`B0`, `B1.1a`, `B1.1b`, `B1.1c`, plus `B1.2_ttl500`) recording
//!    permit wait, Rayon submits, queue wait, and active workers under unified joint CPU window.
//! 4. Unified fixed-window `Regime B` (exact 2.0s observation window + drain tail) comparing
//!    `cold_per_wave` (recovery-blob-only invalidation) vs `warm_continuous`.

use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufWriter, Write},
    num::NonZeroU16,
    path::PathBuf,
    sync::{
        Arc,
        Mutex,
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
        GlobalRuntimeTelemetry,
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
const OUT_BASE: &str = "/home/zzzz/blockchain/mysten/experiments/phase2a3/stage2/results";
const HARNESS_SCOPE: &str = "in_process_component_sim";
const FAULT_MODEL: &str = "unavailable_missing_pairs";
const RTT_MECHANISM: &str = "calibrated_rtt_inject";
const BASE_SEED: u64 = 0x2026_1230_2A32;
const FG_TIMEOUT_MS: f64 = 200.0;
const FG_INTERVAL_US: u64 = 2_000;
const FG_MIN_SAMPLES: usize = 1_000;
const FG_SCHEDULE_LEN: usize = 4_096;
const CAP_10M_DEFAULT: u64 = 4 * MIB;
const CAP_10M_TIGHT: u64 = 256 * 1024;
const CAP_128M_CALIBRATED: u64 = 16 * MIB;

#[derive(Clone, Copy, Debug)]
struct ArmSpec {
    label: &'static str,
    mode: RecoveryComputeReuseMode,
    cap_per_helper: u64,
}

fn boundary_arms(cap_per_helper: u64) -> Vec<ArmSpec> {
    vec![
        ArmSpec {
            label: "B0",
            mode: RecoveryComputeReuseMode::BaselineB0,
            cap_per_helper: 0,
        },
        ArmSpec {
            label: "B1.1-v1",
            mode: RecoveryComputeReuseMode::InFlightCoalescingB1_1,
            cap_per_helper: 0,
        },
        ArmSpec {
            label: "B1.1-v2",
            mode: RecoveryComputeReuseMode::InFlightCoalescingB1_1V2 {
                reduce_pool_submits: true,
                early_permit_release: true,
            },
            cap_per_helper: 0,
        },
        ArmSpec {
            label: "B1.2_ttl500",
            mode: RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: cap_per_helper,
                ttl_ms: 500,
            },
            cap_per_helper,
        },
        ArmSpec {
            label: "B1.2_ttl1000",
            mode: RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: cap_per_helper,
                ttl_ms: 1000,
            },
            cap_per_helper,
        },
    ]
}

fn ablation_arms(include_b1_2: bool) -> Vec<ArmSpec> {
    let mut arms = vec![
        ArmSpec {
            label: "B0",
            mode: RecoveryComputeReuseMode::BaselineB0,
            cap_per_helper: 0,
        },
        ArmSpec {
            label: "B1.1a",
            mode: RecoveryComputeReuseMode::InFlightCoalescingB1_1V2 {
                reduce_pool_submits: false,
                early_permit_release: false,
            },
            cap_per_helper: 0,
        },
        ArmSpec {
            label: "B1.1b",
            mode: RecoveryComputeReuseMode::InFlightCoalescingB1_1V2 {
                reduce_pool_submits: true,
                early_permit_release: false,
            },
            cap_per_helper: 0,
        },
        ArmSpec {
            label: "B1.1c",
            mode: RecoveryComputeReuseMode::InFlightCoalescingB1_1V2 {
                reduce_pool_submits: true,
                early_permit_release: true,
            },
            cap_per_helper: 0,
        },
    ];
    if include_b1_2 {
        arms.push(ArmSpec {
            label: "B1.2_ttl500",
            mode: RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: CAP_10M_DEFAULT,
                ttl_ms: 500,
            },
            cap_per_helper: CAP_10M_DEFAULT,
        });
    }
    arms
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

fn read_proc_mb(path: &str, prefix: &str) -> f64 {
    if let Ok(text) = fs::read_to_string(path) {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix(prefix) {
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

fn mem_available_mb() -> f64 {
    read_proc_mb("/proc/meminfo", "MemAvailable:")
}

fn vm_rss_mb() -> f64 {
    read_proc_mb("/proc/self/status", "VmRSS:")
}

fn peak_rss_mb() -> f64 {
    read_proc_mb("/proc/self/status", "VmHWM:")
}

fn percentile_f64(samples: &[f64], p: f64) -> f64 {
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
            network_address: NetworkAddress(format!("127.0.0.1:{}", 15000 + i)),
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
        "scattered" => {
            let mut pool: Vec<u16> = (0..N_SHARDS).collect();
            pool.shuffle(&mut rng);
            let mut v = pool[..d].to_vec();
            v.sort_unstable();
            v
        }
        _ => panic!("unsupported layout: {layout}"),
    }
}

#[derive(Clone, Debug, Default)]
struct AggReuseStats {
    encode_calls: u64,
    merkle_build_calls: u64,
    coalesced_followers: u64,
    exp_cache_hits: u64,
    evict_cap: u64,
    evict_exp: u64,
}

fn aggregate_stats(stats: &[Arc<ComputeReuseStats>]) -> AggReuseStats {
    let mut agg = AggReuseStats::default();
    for s in stats {
        agg.encode_calls += s.encode_calls.load(Ordering::Relaxed);
        agg.merkle_build_calls += s.merkle_build_calls.load(Ordering::Relaxed);
        agg.coalesced_followers += s.coalesced_followers.load(Ordering::Relaxed);
        agg.exp_cache_hits += s.expanded_cache_hits.load(Ordering::Relaxed);
        agg.evict_cap += s.expanded_cache_evictions_capacity.load(Ordering::Relaxed);
        agg.evict_exp += s.expanded_cache_evictions_expired.load(Ordering::Relaxed);
    }
    agg
}

#[allow(clippy::too_many_arguments)]
fn build_helpers_s2(
    committee: &Committee,
    enc_cfg: &Arc<EncodingConfig>,
    pairs: &Arc<Vec<SliverPair>>,
    target_rtt_ms: u64,
    rtt_seed: u64,
    missing_pairs: &Arc<HashSet<u16>>,
    mode: RecoveryComputeReuseMode,
    max_concurrent: usize,
    global_tel: &Arc<GlobalRuntimeTelemetry>,
    permit_waits_us: &Arc<Mutex<Vec<f64>>>,
    missing_syms_served: Arc<AtomicUsize>,
    max_cache_per_helper: u64,
) -> (
    HashMap<PublicKey, BoxCloneService<Request, Response, NodeServiceError>>,
    Vec<RecoverySymbolService>,
    Vec<Arc<ComputeReuseStats>>,
) {
    let shared_rayon = Arc::new(
        RayonThreadPoolBuilder::new()
            .num_threads(8)
            .thread_name(|i| format!("s2-worker-{i}"))
            .build()
            .expect("rayon pool"),
    );

    let mut services = HashMap::with_capacity(committee.members().len());
    let mut helper_rss = Vec::with_capacity(committee.members().len());
    let mut stats_list = Vec::with_capacity(committee.members().len());

    for (node_idx, member) in committee.members().iter().enumerate() {
        let mut builder = ThreadPoolBuilder::default();
        builder.rayon(RayonThreadPool::new(Arc::clone(&shared_rayon)));
        builder.max_concurrent(Some(max_concurrent));
        let rss = RecoverySymbolService::new(
            max_cache_per_helper,
            Arc::clone(enc_cfg),
            builder.build_bounded(),
            &Registry::default(),
        )
        .with_global_telemetry(Arc::clone(global_tel), node_idx)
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
        let permit_waits_us = Arc::clone(permit_waits_us);
        let node_delay_ms = node_rtt_ms(target_rtt_ms, node_idx, rtt_seed);

        let svc = tower::util::service_fn(move |req: Request| {
            let pairs = Arc::clone(&pairs);
            let rss = rss.clone();
            let shard_ids = shard_ids.clone();
            let enc_cfg = Arc::clone(&enc_cfg);
            let missing_pairs = Arc::clone(&missing_pairs);
            let missing_syms_served = Arc::clone(&missing_syms_served);
            let permit_waits_us = Arc::clone(&permit_waits_us);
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
                            let pw0 = Instant::now();
                            let ready_s = s.ready().await.expect("ready");
                            let pw_us = pw0.elapsed().as_secs_f64() * 1e6;
                            if let Ok(mut g) = permit_waits_us.lock() {
                                g.push(pw_us);
                            }
                            let sym = ready_s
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
}

fn build_fg_derived_schedule(
    enc_cfg: &EncodingConfig,
    fg_pairs: &[SliverPair],
    len: usize,
    seed: u64,
) -> Vec<FgScheduleEntry> {
    let mut rng = StdRng::seed_from_u64(seed);
    let n_shards = enc_cfg.n_shards().get() as usize;
    let source_len = fg_pairs[0].primary.symbols.len();
    let derived_span = n_shards - source_len;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let helper_idx = rng.gen_range(0..N_NODES);
        let pair_idx = rng.gen_range(0..n_shards);
        let target_sec_idx = source_len + rng.gen_range(0..derived_span);
        assert!(target_sec_idx >= source_len);
        let target_pair =
            SliverIndex(target_sec_idx as u16).to_pair_index::<Secondary>(enc_cfg.n_shards());
        out.push(FgScheduleEntry {
            helper_idx,
            pair_idx,
            target_pair,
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
    timeout_rate: f64,
    svc_p50_ms: f64,
    svc_p99_ms: f64,
    e2e_p99_ms: f64,
}

async fn run_open_loop_fg(
    helper_rss: Vec<RecoverySymbolService>,
    fg_pairs: Arc<Vec<SliverPair>>,
    fg_meta: Arc<VerifiedBlobMetadataWithId>,
    fg_schedule: Arc<Vec<FgScheduleEntry>>,
    permit_waits_us: Arc<Mutex<Vec<f64>>>,
    min_samples: usize,
    interval_us: u64,
) -> FgSummary {
    let fg_rss: Vec<RecoverySymbolService> = helper_rss
        .into_iter()
        .map(|s| s.with_request_origin("foreground"))
        .collect();
    let mut ticker = tokio::time::interval(Duration::from_micros(interval_us));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Burst);

    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(min_samples);
    for seq in 0..min_samples {
        ticker.tick().await;
        let scheduled_at = t0 + Duration::from_micros(seq as u64 * interval_us);
        let actual_submit_at = Instant::now();
        let entry = fg_schedule[seq % fg_schedule.len()].clone();
        let mut svc = fg_rss[entry.helper_idx % fg_rss.len()].clone();
        let src_sliver = Arc::new(Sliver::Primary(fg_pairs[entry.pair_idx].primary.clone()));
        let blob_id = *fg_meta.blob_id();
        let pwaits = Arc::clone(&permit_waits_us);
        handles.push(tokio::spawn(async move {
            let fut = async move {
                let pw0 = Instant::now();
                let ready = svc.ready().await.expect("fg ready");
                let pw_us = pw0.elapsed().as_secs_f64() * 1e6;
                if let Ok(mut g) = pwaits.lock() {
                    g.push(pw_us);
                }
                ready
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

    let mut samples = Vec::with_capacity(handles.len());
    for h in handles {
        samples.push(h.await.expect("fg join"));
    }
    let timeout_count = samples.iter().filter(|s| s.timed_out).count();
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
        timeout_rate: timeout_count as f64 / samples.len() as f64,
        svc_p50_ms: percentile_f64(&svc_ok, 0.50),
        svc_p99_ms: percentile_f64(&svc_ok, 0.99),
        e2e_p99_ms: percentile_f64(&e2e_ok, 0.99),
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

fn settle_all_helpers(helpers: &[RecoverySymbolService]) -> u64 {
    let mut sum = 0u64;
    for h in helpers {
        sum += h.settled_expanded_cache_bytes();
    }
    sum
}

/// Test 1: Memory audit (`settled_resident <= configured_cap`) + `10 MiB` benefit boundary anchors.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn run_phase2a3_stage2_mem_audit_and_10mib() {
    recovery_trace::flush_and_disable();
    fs::create_dir_all(OUT_BASE).expect("results dir");

    let enc_cfg = Arc::new(EncodingConfig::new(NonZeroU16::new(N_SHARDS).expect("nz")));
    let config = enc_cfg.get_for_type(EncodingType::RS2);
    let (committee, active) = build_committee_100(BASE_SEED);
    let data = deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ (10 * MIB));
    let (pairs, meta) = config.encode_with_metadata(data).expect("encode 10MiB");
    let pairs = Arc::new(pairs);
    let meta = Arc::new(meta);

    // Part A: Memory Audit Slice (5 paired rounds).
    let mem_path = PathBuf::from(OUT_BASE).join("memory_audit.csv");
    let mut mw = BufWriter::new(File::create(&mem_path).expect("memory_audit.csv"));
    writeln!(
        mw,
        "harness_scope,blob_label,d,rtt_target_ms,mode,rep,arm,configured_total_cap_mb,settled_resident_mb,global_resident_peak_mb,global_unsettled_peak_mb,pending_eviction_peak_mb,in_flight_expanded_peak_mb,inflight_table_peak_entries,inflight_waiters_peak,evict_cap,evict_exp,encode_calls"
    )
    .expect("header");

    let mem_arms = [
        ArmSpec {
            label: "B0",
            mode: RecoveryComputeReuseMode::BaselineB0,
            cap_per_helper: 0,
        },
        ArmSpec {
            label: "B1.1-v2",
            mode: RecoveryComputeReuseMode::InFlightCoalescingB1_1V2 {
                reduce_pool_submits: true,
                early_permit_release: true,
            },
            cap_per_helper: 0,
        },
        ArmSpec {
            label: "B1.2_ttl500_cap256k",
            mode: RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: CAP_10M_TIGHT,
                ttl_ms: 500,
            },
            cap_per_helper: CAP_10M_TIGHT,
        },
        ArmSpec {
            label: "B1.2_ttl500_cap4m",
            mode: RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: CAP_10M_DEFAULT,
                ttl_ms: 500,
            },
            cap_per_helper: CAP_10M_DEFAULT,
        },
    ];

    for (mode, rtt_ms) in [
        ("multi_target_conc", 0u64),
        ("multi_target_conc", 50),
        ("multi_target_seq", 0),
        ("multi_target_seq", 50),
    ] {
        for rep in 0..5usize {
            let seed = BASE_SEED ^ 0xA000 ^ (rtt_ms << 8) ^ (rep as u64);
            let missing = sample_missing_pairs(7, "scattered", seed);
            let missing_set = Arc::new(missing.iter().copied().collect::<HashSet<u16>>());
            let tasks = build_tasks(&missing, mode);

            for arm in mem_arms {
                let gt = Arc::new(GlobalRuntimeTelemetry::default());
                let pwaits = Arc::new(Mutex::new(Vec::new()));
                let miss = Arc::new(AtomicUsize::new(0));
                let (services, helpers, stats_list) = build_helpers_s2(
                    &committee,
                    &enc_cfg,
                    &pairs,
                    rtt_ms,
                    seed,
                    &missing_set,
                    arm.mode,
                    64,
                    &gt,
                    &pwaits,
                    Arc::clone(&miss),
                    64,
                );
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

                let _ = execute_wave(&cs, &tasks, mode, &meta, &pairs).await;
                let settled_bytes = settle_all_helpers(&helpers);
                let agg = aggregate_stats(&stats_list);
                let cap_total_bytes = arm.cap_per_helper * (N_NODES as u64);
                if arm.cap_per_helper > 0 {
                    assert!(
                        settled_bytes <= cap_total_bytes,
                        "{} settled {} > cap {}",
                        arm.label,
                        settled_bytes,
                        cap_total_bytes
                    );
                }
                let mib = (1024 * 1024) as f64;
                writeln!(
                    mw,
                    "{HARNESS_SCOPE},10MiB,7,{rtt_ms},{mode},{rep},{},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{}",
                    arm.label,
                    cap_total_bytes as f64 / mib,
                    settled_bytes as f64 / mib,
                    gt.cache_resident_peak_bytes.load(Ordering::Relaxed) as f64 / mib,
                    gt.cache_unsettled_peak_bytes.load(Ordering::Relaxed) as f64 / mib,
                    gt.cache_pending_eviction_peak_bytes.load(Ordering::Relaxed) as f64 / mib,
                    gt.in_flight_expanded_peak_bytes.load(Ordering::Relaxed) as f64 / mib,
                    gt.inflight_table_entries_peak.load(Ordering::Relaxed),
                    gt.inflight_waiters_peak.load(Ordering::Relaxed),
                    agg.evict_cap,
                    agg.evict_exp,
                    agg.encode_calls,
                )
                .expect("write mem row");
                mw.flush().expect("flush");
            }
        }
        println!("[mem-audit] {mode} rtt={rtt_ms} done");
    }

    // Part B: 10 MiB benefit boundary anchors (10 paired rounds, rotated arm order).
    let b10_path = PathBuf::from(OUT_BASE).join("boundary_10mib.csv");
    let mut bw = BufWriter::new(File::create(&b10_path).expect("boundary_10mib.csv"));
    writeln!(
        bw,
        "harness_scope,fault_model,rtt_mechanism,blob_label,d,rtt_target_ms,rep,arm,seed,wall_ms,cpu_core_sec,peak_rss_mb,encode_calls,merkle_builds,coalesced_followers,exp_cache_hits,evict_cap,evict_exp,rayon_submits,qwait_p50_us,qwait_p99_us,active_workers_avg,active_workers_peak,settled_resident_mb,global_resident_peak_mb,in_flight_expanded_peak_mb,inflight_table_peak_entries,inflight_waiters_peak"
    )
    .expect("header");

    let arms = boundary_arms(CAP_10M_DEFAULT);
    for (d, rtt_ms) in [(1usize, 0u64), (7, 0), (7, 50), (22, 0), (22, 50)] {
        for rep in 0..10usize {
            let seed = BASE_SEED ^ 0x1000_0000 ^ ((d as u64) << 20) ^ (rtt_ms << 10) ^ (rep as u64);
            let missing = sample_missing_pairs(d, "scattered", seed);
            let missing_set = Arc::new(missing.iter().copied().collect::<HashSet<u16>>());
            let tasks = build_tasks(&missing, "multi_target_conc");
            for offset in 0..arms.len() {
                let arm = arms[(rep + offset) % arms.len()];
                let gt = Arc::new(GlobalRuntimeTelemetry::default());
                let pwaits = Arc::new(Mutex::new(Vec::new()));
                let miss = Arc::new(AtomicUsize::new(0));
                let (services, helpers, stats_list) = build_helpers_s2(
                    &committee,
                    &enc_cfg,
                    &pairs,
                    rtt_ms,
                    seed,
                    &missing_set,
                    arm.mode,
                    64,
                    &gt,
                    &pwaits,
                    Arc::clone(&miss),
                    64,
                );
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
                let t0 = Instant::now();
                let _ = execute_wave(&cs, &tasks, "multi_target_conc", &meta, &pairs).await;
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let cpu_sec = (cpu_core_sec() - cpu0).max(0.0);
                let settled = settle_all_helpers(&helpers);
                let agg = aggregate_stats(&stats_list);
                let (q50, q99) = gt.queue_wait_percentiles_us();
                let mib = (1024 * 1024) as f64;
                assert_eq!(miss.load(Ordering::Relaxed), 0);

                writeln!(
                    bw,
                    "{HARNESS_SCOPE},{FAULT_MODEL},{RTT_MECHANISM},10MiB,{d},{rtt_ms},{rep},{},{seed:#x},{wall_ms:.3},{cpu_sec:.4},{:.1},{},{},{},{},{},{},{},{q50:.1},{q99:.1},{:.2},{},{:.3},{:.3},{:.3},{},{}",
                    arm.label,
                    peak_rss_mb(),
                    agg.encode_calls,
                    agg.merkle_build_calls,
                    agg.coalesced_followers,
                    agg.exp_cache_hits,
                    agg.evict_cap,
                    agg.evict_exp,
                    gt.rayon_submits.load(Ordering::Relaxed),
                    gt.active_workers_avg(),
                    gt.active_workers_peak.load(Ordering::Relaxed),
                    settled as f64 / mib,
                    gt.cache_resident_peak_bytes.load(Ordering::Relaxed) as f64 / mib,
                    gt.in_flight_expanded_peak_bytes.load(Ordering::Relaxed) as f64 / mib,
                    gt.inflight_table_entries_peak.load(Ordering::Relaxed),
                    gt.inflight_waiters_peak.load(Ordering::Relaxed),
                )
                .expect("write b10");
                bw.flush().expect("flush");
            }
            println!("[boundary-10MiB] d={d} rtt={rtt_ms} rep={rep} done");
        }
    }
    println!("[stage2-10MiB] done -> {} & {}", mem_path.display(), b10_path.display());
}

/// Test 2: `128 MiB` benefit boundary anchors with WSL memory safety guard and calibrated `16 MiB/helper` cap.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn run_phase2a3_stage2_128mib() {
    recovery_trace::flush_and_disable();
    fs::create_dir_all(OUT_BASE).expect("results dir");
    let b128_path = PathBuf::from(OUT_BASE).join("boundary_128mib.csv");
    let mut bw = BufWriter::new(File::create(&b128_path).expect("boundary_128mib.csv"));
    writeln!(
        bw,
        "harness_scope,fault_model,rtt_mechanism,blob_label,d,rtt_target_ms,rep,arm,seed,wall_ms,cpu_core_sec,peak_rss_mb,mem_avail_mb,encode_calls,merkle_builds,coalesced_followers,exp_cache_hits,evict_cap,evict_exp,rayon_submits,qwait_p50_us,qwait_p99_us,active_workers_avg,active_workers_peak,settled_resident_mb,global_resident_peak_mb,in_flight_expanded_peak_mb,inflight_table_peak_entries,inflight_waiters_peak"
    )
    .expect("header");

    println!(
        "[boundary-128MiB] pre-encode: MemAvail={:.0}MiB VmRSS={:.0}MiB",
        mem_available_mb(),
        vm_rss_mb()
    );
    let enc_cfg = Arc::new(EncodingConfig::new(NonZeroU16::new(N_SHARDS).expect("nz")));
    let config = enc_cfg.get_for_type(EncodingType::RS2);
    let (committee, active) = build_committee_100(BASE_SEED);
    let data = deterministic_bytes((128 * MIB) as usize, BASE_SEED ^ (128 * MIB));
    let (pairs, meta) = config.encode_with_metadata(data).expect("encode 128MiB");
    let pairs = Arc::new(pairs);
    let meta = Arc::new(meta);
    println!(
        "[boundary-128MiB] post-encode: MemAvail={:.0}MiB VmRSS={:.0}MiB VmHWM={:.0}MiB",
        mem_available_mb(),
        vm_rss_mb(),
        peak_rss_mb()
    );

    let arms = boundary_arms(CAP_128M_CALIBRATED);
    for (d, rtt_ms) in [(1usize, 0u64), (7, 0), (7, 50), (22, 0), (22, 50)] {
        let avail = mem_available_mb();
        let rss = vm_rss_mb();
        assert!(
            avail >= 2048.0 && rss <= 8192.0,
            "WSL memory guard triggered before 128MiB d={d} rtt={rtt_ms}: MemAvail={avail:.0}MiB VmRSS={rss:.0}MiB"
        );
        for rep in 0..10usize {
            let seed = BASE_SEED ^ 0x2000_0000 ^ ((d as u64) << 20) ^ (rtt_ms << 10) ^ (rep as u64);
            let missing = sample_missing_pairs(d, "scattered", seed);
            let missing_set = Arc::new(missing.iter().copied().collect::<HashSet<u16>>());
            let tasks = build_tasks(&missing, "multi_target_conc");
            for offset in 0..arms.len() {
                let arm = arms[(rep + offset) % arms.len()];
                let gt = Arc::new(GlobalRuntimeTelemetry::default());
                let pwaits = Arc::new(Mutex::new(Vec::new()));
                let miss = Arc::new(AtomicUsize::new(0));
                let (services, helpers, stats_list) = build_helpers_s2(
                    &committee,
                    &enc_cfg,
                    &pairs,
                    rtt_ms,
                    seed,
                    &missing_set,
                    arm.mode,
                    64,
                    &gt,
                    &pwaits,
                    Arc::clone(&miss),
                    64,
                );
                let cs = Arc::new(
                    NodeCommitteeService::builder()
                        .randomness(StdRng::seed_from_u64(seed ^ 0x5555))
                        .config(CommitteeServiceConfig {
                            experimental_sliver_recovery_additional_symbols: 0,
                            sliver_request_timeout: Duration::from_secs(60),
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
                let t0 = Instant::now();
                let _ = execute_wave(&cs, &tasks, "multi_target_conc", &meta, &pairs).await;
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let cpu_sec = (cpu_core_sec() - cpu0).max(0.0);
                let settled = settle_all_helpers(&helpers);
                let agg = aggregate_stats(&stats_list);
                let (q50, q99) = gt.queue_wait_percentiles_us();
                let mib = (1024 * 1024) as f64;
                assert_eq!(miss.load(Ordering::Relaxed), 0);

                let cur_avail = mem_available_mb();
                let cur_rss = vm_rss_mb();
                writeln!(
                    bw,
                    "{HARNESS_SCOPE},{FAULT_MODEL},{RTT_MECHANISM},128MiB,{d},{rtt_ms},{rep},{},{seed:#x},{wall_ms:.3},{cpu_sec:.4},{:.1},{cur_avail:.0},{},{},{},{},{},{},{},{q50:.1},{q99:.1},{:.2},{},{:.3},{:.3},{:.3},{},{}",
                    arm.label,
                    peak_rss_mb(),
                    agg.encode_calls,
                    agg.merkle_build_calls,
                    agg.coalesced_followers,
                    agg.exp_cache_hits,
                    agg.evict_cap,
                    agg.evict_exp,
                    gt.rayon_submits.load(Ordering::Relaxed),
                    gt.active_workers_avg(),
                    gt.active_workers_peak.load(Ordering::Relaxed),
                    settled as f64 / mib,
                    gt.cache_resident_peak_bytes.load(Ordering::Relaxed) as f64 / mib,
                    gt.in_flight_expanded_peak_bytes.load(Ordering::Relaxed) as f64 / mib,
                    gt.inflight_table_entries_peak.load(Ordering::Relaxed),
                    gt.inflight_waiters_peak.load(Ordering::Relaxed),
                )
                .expect("write b128");
                bw.flush().expect("flush");
                for h in &helpers {
                    h.clear_cache_for_test();
                }
                assert!(
                    cur_avail >= 2048.0 && cur_rss <= 8192.0,
                    "WSL memory guard triggered after 128MiB d={d} rtt={rtt_ms} rep={rep}: MemAvail={cur_avail:.0}MiB VmRSS={cur_rss:.0}MiB"
                );
            }
            println!(
                "[boundary-128MiB] d={d} rtt={rtt_ms} rep={rep} done (MemAvail={:.0}MiB VmRSS={:.0}MiB)",
                mem_available_mb(),
                vm_rss_mb()
            );
        }
    }
    println!("[boundary-128MiB] done -> {}", b128_path.display());
}

/// Test 3: 4-arm mechanism ablation (`B0/B1.1a/B1.1b/B1.1c`) + unified fixed-window `Regime B`.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn run_phase2a3_stage2_ablation_and_fg_qos() {
    recovery_trace::flush_and_disable();
    fs::create_dir_all(OUT_BASE).expect("results dir");
    let ab_path = PathBuf::from(OUT_BASE).join("ablation_regime_c.csv");
    let ub_path = PathBuf::from(OUT_BASE).join("unified_regime_b.csv");
    let mut aw = BufWriter::new(File::create(&ab_path).expect("ablation_regime_c.csv"));
    let mut uw = BufWriter::new(File::create(&ub_path).expect("unified_regime_b.csv"));

    writeln!(
        aw,
        "harness_scope,fault_model,rtt_target_ms,max_concurrent,mode,rep,arm,n_waves,joint_wall_sec,joint_cpu_core_sec,encode_calls,rayon_submits,qwait_p50_us,qwait_p99_us,permit_wait_p50_us,permit_wait_p99_us,permit_wait_max_us,active_workers_avg,active_workers_peak,fg_svc_p50_ms,fg_svc_p99_ms,fg_e2e_p99_ms,fg_timeout_rate"
    )
    .expect("header ab");
    writeln!(
        uw,
        "harness_scope,fault_model,cache_mode,rtt_target_ms,rep,arm,window_2s_waves,window_2s_throughput_mibs,total_waves,drain_tail_ms,joint_wall_sec,joint_cpu_core_sec,encode_calls,fg_svc_p50_ms,fg_svc_p99_ms,fg_e2e_p99_ms,fg_timeout_rate"
    )
    .expect("header ub");

    let enc_cfg = Arc::new(EncodingConfig::new(NonZeroU16::new(N_SHARDS).expect("nz")));
    let config = enc_cfg.get_for_type(EncodingType::RS2);
    let (committee, active) = build_committee_100(BASE_SEED);

    let rec_data = deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ (10 * MIB));
    let (pairs, meta) = config.encode_with_metadata(rec_data).expect("encode rec");
    let pairs = Arc::new(pairs);
    let meta = Arc::new(meta);
    let rec_blob_id = *meta.blob_id();

    let fg_data = deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ 0xF0FE_0001);
    let (fg_pairs, fg_meta) = config.encode_with_metadata(fg_data).expect("encode fg");
    let fg_pairs = Arc::new(fg_pairs);
    let fg_meta = Arc::new(fg_meta);
    let fg_sched = Arc::new(build_fg_derived_schedule(
        &enc_cfg,
        &fg_pairs,
        FG_SCHEDULE_LEN,
        BASE_SEED ^ 0xF0FE_0002,
    ));

    // 1. No-recovery FG baseline (3 reps).
    for rep in 0..3usize {
        let gt = Arc::new(GlobalRuntimeTelemetry::default());
        let pwaits = Arc::new(Mutex::new(Vec::new()));
        let empty = Arc::new(HashSet::new());
        let miss = Arc::new(AtomicUsize::new(0));
        let (_svc, helpers, _st) = build_helpers_s2(
            &committee,
            &enc_cfg,
            &pairs,
            0,
            BASE_SEED ^ (rep as u64),
            &empty,
            RecoveryComputeReuseMode::BaselineB0,
            64,
            &gt,
            &pwaits,
            miss,
            64,
        );
        let cpu0 = cpu_core_sec();
        let t0 = Instant::now();
        let fg = run_open_loop_fg(
            helpers,
            Arc::clone(&fg_pairs),
            Arc::clone(&fg_meta),
            Arc::clone(&fg_sched),
            Arc::clone(&pwaits),
            FG_MIN_SAMPLES,
            FG_INTERVAL_US,
        )
        .await;
        let wall = t0.elapsed().as_secs_f64();
        let cpu = (cpu_core_sec() - cpu0).max(0.0);
        let (q50, q99) = gt.queue_wait_percentiles_us();
        let pw_vec = pwaits.lock().expect("pw").clone();
        writeln!(
            aw,
            "{HARNESS_SCOPE},{FAULT_MODEL},0,64,fg_baseline_no_recovery,{rep},B0,0,{wall:.3},{cpu:.4},0,{},{q50:.1},{q99:.1},{:.1},{:.1},{:.1},{:.2},{},{:.2},{:.2},{:.2},{:.4}",
            gt.rayon_submits.load(Ordering::Relaxed),
            percentile_f64(&pw_vec, 0.50),
            percentile_f64(&pw_vec, 0.99),
            pw_vec.iter().copied().fold(0.0, f64::max),
            gt.active_workers_avg(),
            gt.active_workers_peak.load(Ordering::Relaxed),
            fg.svc_p50_ms,
            fg.svc_p99_ms,
            fg.e2e_p99_ms,
            fg.timeout_rate,
        )
        .expect("write base");
        aw.flush().expect("flush");
    }

    // 2. Regime C 4-arm mechanism ablation (unified joint window & recovery-blob-only clearing).
    for (rtt_ms, max_conc, period_ms, n_waves, reps, include_b1_2) in [
        (50u64, 64usize, 420u64, 5usize, 10usize, true),
        (0, 64, 320, 6, 10, true),
        (50, 8, 420, 5, 5, false),
    ] {
        let arms = ablation_arms(include_b1_2);
        for rep in 0..reps {
            let seed = BASE_SEED ^ 0xAB00_0000 ^ (rtt_ms << 12) ^ ((max_conc as u64) << 8) ^ (rep as u64);
            let missing = sample_missing_pairs(7, "scattered", seed);
            let missing_set = Arc::new(missing.iter().copied().collect::<HashSet<u16>>());
            let tasks = build_tasks(&missing, "multi_target_conc");
            for offset in 0..arms.len() {
                let arm = arms[(rep + offset) % arms.len()];
                let gt = Arc::new(GlobalRuntimeTelemetry::default());
                let pwaits = Arc::new(Mutex::new(Vec::new()));
                let miss = Arc::new(AtomicUsize::new(0));
                let (services, helpers, stats_list) = build_helpers_s2(
                    &committee,
                    &enc_cfg,
                    &pairs,
                    rtt_ms,
                    seed,
                    &missing_set,
                    arm.mode,
                    max_conc,
                    &gt,
                    &pwaits,
                    Arc::clone(&miss),
                    64,
                );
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

                // Unified joint timing window spanning BOTH recovery and FG completion.
                let cpu0 = cpu_core_sec();
                let t0 = Instant::now();
                let fg_h = tokio::spawn(run_open_loop_fg(
                    helpers.clone(),
                    Arc::clone(&fg_pairs),
                    Arc::clone(&fg_meta),
                    Arc::clone(&fg_sched),
                    Arc::clone(&pwaits),
                    FG_MIN_SAMPLES,
                    FG_INTERVAL_US,
                ));
                let mut ticker = tokio::time::interval(Duration::from_millis(period_ms));
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Burst);
                for _w in 0..n_waves {
                    ticker.tick().await;
                    for h in &helpers {
                        h.clear_blob_cache_for_test(rec_blob_id);
                    }
                    let _ = execute_wave(&cs, &tasks, "multi_target_conc", &meta, &pairs).await;
                }
                let fg = fg_h.await.expect("fg join");
                let joint_wall = t0.elapsed().as_secs_f64();
                let joint_cpu = (cpu_core_sec() - cpu0).max(0.0);
                let agg = aggregate_stats(&stats_list);
                let (q50, q99) = gt.queue_wait_percentiles_us();
                let pw_vec = pwaits.lock().expect("pw").clone();
                assert_eq!(miss.load(Ordering::Relaxed), 0);

                writeln!(
                    aw,
                    "{HARNESS_SCOPE},{FAULT_MODEL},{rtt_ms},{max_conc},ablation_regime_c,{rep},{},{n_waves},{joint_wall:.3},{joint_cpu:.4},{},{},{q50:.1},{q99:.1},{:.1},{:.1},{:.1},{:.2},{},{:.2},{:.2},{:.2},{:.4}",
                    arm.label,
                    agg.encode_calls,
                    gt.rayon_submits.load(Ordering::Relaxed),
                    percentile_f64(&pw_vec, 0.50),
                    percentile_f64(&pw_vec, 0.99),
                    pw_vec.iter().copied().fold(0.0, f64::max),
                    gt.active_workers_avg(),
                    gt.active_workers_peak.load(Ordering::Relaxed),
                    fg.svc_p50_ms,
                    fg.svc_p99_ms,
                    fg.e2e_p99_ms,
                    fg.timeout_rate,
                )
                .expect("write ab");
                aw.flush().expect("flush");
            }
            println!("[ablation] rtt={rtt_ms} mc={max_conc} rep={rep} done");
        }
    }

    // 3. Unified Regime B: exact 2.000s observation window + drain tail (cold vs warm continuous).
    let ub_arms = [
        ArmSpec {
            label: "B0",
            mode: RecoveryComputeReuseMode::BaselineB0,
            cap_per_helper: 0,
        },
        ArmSpec {
            label: "B1.1c",
            mode: RecoveryComputeReuseMode::InFlightCoalescingB1_1V2 {
                reduce_pool_submits: true,
                early_permit_release: true,
            },
            cap_per_helper: 0,
        },
        ArmSpec {
            label: "B1.2_ttl500",
            mode: RecoveryComputeReuseMode::ExpandedSymbolCacheB1_2 {
                max_bytes: CAP_10M_DEFAULT,
                ttl_ms: 500,
            },
            cap_per_helper: CAP_10M_DEFAULT,
        },
    ];
    for (cache_mode, reps) in [("cold_per_wave", 10usize), ("warm_continuous", 5usize)] {
        for rep in 0..reps {
            let seed = BASE_SEED ^ 0xBB00_0000 ^ (rep as u64);
            let missing = sample_missing_pairs(7, "scattered", seed);
            let missing_set = Arc::new(missing.iter().copied().collect::<HashSet<u16>>());
            let tasks = build_tasks(&missing, "multi_target_conc");
            for offset in 0..ub_arms.len() {
                let arm = ub_arms[(rep + offset) % ub_arms.len()];
                let gt = Arc::new(GlobalRuntimeTelemetry::default());
                let pwaits = Arc::new(Mutex::new(Vec::new()));
                let miss = Arc::new(AtomicUsize::new(0));
                let (services, helpers, stats_list) = build_helpers_s2(
                    &committee,
                    &enc_cfg,
                    &pairs,
                    50,
                    seed,
                    &missing_set,
                    arm.mode,
                    64,
                    &gt,
                    &pwaits,
                    Arc::clone(&miss),
                    64,
                );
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
                let t0 = Instant::now();
                let deadline = t0 + Duration::from_secs(2);
                let fg_h = tokio::spawn(run_open_loop_fg(
                    helpers.clone(),
                    Arc::clone(&fg_pairs),
                    Arc::clone(&fg_meta),
                    Arc::clone(&fg_sched),
                    Arc::clone(&pwaits),
                    FG_MIN_SAMPLES,
                    FG_INTERVAL_US,
                ));

                let mut waves_in_2s = 0usize;
                let mut bytes_in_2s = 0usize;
                let mut total_waves = 0usize;
                while Instant::now() < deadline {
                    if cache_mode == "cold_per_wave" {
                        for h in &helpers {
                            h.clear_blob_cache_for_test(rec_blob_id);
                        }
                    }
                    let wb = execute_wave(&cs, &tasks, "multi_target_conc", &meta, &pairs).await;
                    total_waves += 1;
                    if Instant::now() <= deadline {
                        waves_in_2s += 1;
                        bytes_in_2s += wb;
                    }
                }
                let drain_tail_ms = Instant::now()
                    .saturating_duration_since(deadline)
                    .as_secs_f64()
                    * 1e3;
                let fg = fg_h.await.expect("fg join");
                let joint_wall = t0.elapsed().as_secs_f64();
                let joint_cpu = (cpu_core_sec() - cpu0).max(0.0);
                let agg = aggregate_stats(&stats_list);
                let thr2s = (bytes_in_2s as f64 / (1024.0 * 1024.0)) / 2.0;

                writeln!(
                    uw,
                    "{HARNESS_SCOPE},{FAULT_MODEL},{cache_mode},50,{rep},{},{waves_in_2s},{thr2s:.3},{total_waves},{drain_tail_ms:.2},{joint_wall:.3},{joint_cpu:.4},{},{:.2},{:.2},{:.2},{:.4}",
                    arm.label,
                    agg.encode_calls,
                    fg.svc_p50_ms,
                    fg.svc_p99_ms,
                    fg.e2e_p99_ms,
                    fg.timeout_rate,
                )
                .expect("write ub");
                uw.flush().expect("flush");
            }
            println!("[unified-b] {cache_mode} rep={rep} done");
        }
    }
    println!("[stage2-ablation] done -> {} & {}", ab_path.display(), ub_path.display());
}
