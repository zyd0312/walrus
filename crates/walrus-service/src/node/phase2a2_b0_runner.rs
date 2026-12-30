// Copyright (c) Walrus Foundation
// SPDX-License-Identifier: Apache-2.0

//! Phase 2A-2 pure-B0 baseline matrix runner (`n_shards = 1000`).
//!
//! Runs unmodified Walrus B0 recovery (`NodeCommitteeService`, `RecoverSliver`, `SymbolTracker`,
//! `RemainingShards`, `RecoverySymbolService` on `BoundedThreadPool`) over a mainnet-realistic
//! 100-node committee (10 shards/node, avoiding 4-node helper aggregation distortion) with
//! calibrated per-RPC RTT injection (`rtt_mechanism = calibrated_rtt_inject`, since non-interactive
//! `sudo` for `tc/netem` is unavailable in this WSL2 environment).
//!
//! Run with:
//! ```bash
//! CXXFLAGS="-include cstdint" cargo +1.98 test --no-default-features --features test-utils \
//!   --profile test-opt --config 'profile.test-opt.debug=0' --offline -j 2 \
//!   -p walrus-service --lib phase2a2_b0_runner -- --ignored --nocapture --test-threads=1
//! ```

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
    SliverPairIndex,
    SliverType,
    encoding::{EncodingConfig, EncodingFactory as _, SliverPair},
    keys::{NetworkKeyPair, ProtocolKeyPair},
    metadata::VerifiedBlobMetadataWithId,
};
use walrus_sdk::active_committees::ActiveCommittees;
use walrus_storage_node_client::error::ClientBuildError;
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
    recovery_symbol_service::{RecoverySymbolRequest, RecoverySymbolService},
    recovery_trace::{self, RecoveryTraceEvent},
    thread_pool::{RayonThreadPool, ThreadPoolBuilder},
};

const MIB: u64 = 1024 * 1024;
const N_SHARDS: u16 = 1000;
const N_NODES: usize = 100;
const OUT_BASE: &str = "/home/zzzz/blockchain/mysten/experiments/phase2a2";
const OUT_BASE_V2: &str = "/home/zzzz/blockchain/mysten/experiments/phase2a2/v2";
const HARNESS_SCOPE: &str = "in_process_component_sim";
const FAULT_MODEL_UNAVAILABLE: &str = "unavailable_missing_pairs";
const RTT_MECHANISM: &str = "calibrated_rtt_inject";
const BASE_SEED: u64 = 0x2026_1230_2A02;
const FG_TIMEOUT_MS: f64 = 200.0;
const FG_TARGET_RPS: u64 = 500;
const FG_INTERVAL_US: u64 = 2_000;
const FG_MIN_SAMPLES: usize = 1_000;
const FG_SCHEDULE_LEN: usize = 4_096;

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

fn median_ms(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// Deterministic per-node RTT model: baseline ±10% heterogeneity + 5% slow-node tail (2.0x–3.0x).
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
            network_address: NetworkAddress(format!("127.0.0.1:{}", 12000 + i)),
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
            (0..d).map(|offset| ((start + offset) % N_SHARDS as usize) as u16).collect()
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

fn build_helpers(
    committee: &Committee,
    enc_cfg: &Arc<EncodingConfig>,
    pairs: &Arc<Vec<SliverPair>>,
    target_rtt_ms: u64,
    rtt_seed: u64,
    rtt_samples: Arc<Mutex<Vec<f64>>>,
    max_cache_per_helper: u64,
) -> (
    HashMap<PublicKey, BoxCloneService<Request, Response, NodeServiceError>>,
    Vec<RecoverySymbolService>,
) {
    // Shared 8-thread Rayon pool modeling CPU budget contention across helpers & foreground.
    let shared_rayon = Arc::new(
        RayonThreadPoolBuilder::new()
            .num_threads(8)
            .thread_name(|i| format!("b0-worker-{i}"))
            .build()
            .expect("rayon pool"),
    );

    let mut services = HashMap::with_capacity(committee.members().len());
    let mut helper_rss = Vec::with_capacity(committee.members().len());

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
        .with_helper_node_id(format!("helper-{node_idx:02}"));
        helper_rss.push(rss.clone());

        let pairs = Arc::clone(pairs);
        let shard_ids = member.shard_ids.clone();
        let enc_cfg = Arc::clone(enc_cfg);
        let rtt_samples = Arc::clone(&rtt_samples);
        let node_delay_ms = node_rtt_ms(target_rtt_ms, node_idx, rtt_seed);

        let svc = tower::util::service_fn(move |req: Request| {
            let pairs = Arc::clone(&pairs);
            let rss = rss.clone();
            let shard_ids = shard_ids.clone();
            let enc_cfg = Arc::clone(&enc_cfg);
            let rtt_samples = Arc::clone(&rtt_samples);
            async move {
                match req {
                    Request::ListVerifiedRecoverySymbols {
                        filter,
                        metadata,
                        target_index,
                        target_type,
                    } => {
                        let req_t0 = Instant::now();
                        if node_delay_ms > 0.0 {
                            tokio::time::sleep(Duration::from_secs_f64(node_delay_ms * 0.5e-3))
                                .await;
                        }
                        let target_pair = if target_type == SliverType::Primary {
                            target_index.to_pair_index::<walrus_core::encoding::Primary>(
                                enc_cfg.n_shards(),
                            )
                        } else {
                            target_index.to_pair_index::<walrus_core::encoding::Secondary>(
                                enc_cfg.n_shards(),
                            )
                        };
                        let mut out = Vec::with_capacity(shard_ids.len());
                        for &sid in &shard_ids {
                            let pair_idx =
                                sid.to_pair_index(enc_cfg.n_shards(), metadata.blob_id());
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
                                out.push(sym);
                            }
                        }
                        if node_delay_ms > 0.0 {
                            tokio::time::sleep(Duration::from_secs_f64(node_delay_ms * 0.5e-3))
                                .await;
                        }
                        let meas_ms = req_t0.elapsed().as_secs_f64() * 1e3;
                        if let Ok(mut g) = rtt_samples.lock() {
                            g.push(meas_ms);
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

    (services, helper_rss)
}

struct CellSpec {
    blob_size: u64,
    blob_label: &'static str,
    d: usize,
    layout: &'static str,
    rtt_ms: u64,
    mode: &'static str,
    enqueue_order: &'static str,
    fg_load: &'static str,
    reps: usize,
}

fn build_core_matrix() -> Vec<CellSpec> {
    let mut cells = Vec::new();

    // 10 MiB core matrix (2 paired repeats per cell)
    for &rtt_ms in &[0u64, 50, 100] {
        for &layout in &["contiguous", "scattered"] {
            for &fg_load in &["idle", "medium"] {
                // d=1 single target
                cells.push(CellSpec {
                    blob_size: 10 * MIB,
                    blob_label: "10MiB",
                    d: 1,
                    layout,
                    rtt_ms,
                    mode: "single_target",
                    enqueue_order: "simultaneous_enqueue",
                    fg_load,
                    reps: 2,
                });
                // d=7 multi_target_conc: mandatory enqueue order contrast
                for &enq in &["seq_scan_enqueue", "simultaneous_enqueue"] {
                    cells.push(CellSpec {
                        blob_size: 10 * MIB,
                        blob_label: "10MiB",
                        d: 7,
                        layout,
                        rtt_ms,
                        mode: "multi_target_conc",
                        enqueue_order: enq,
                        fg_load,
                        reps: 2,
                    });
                }
                // d=7 multi_receiver (4 receivers recovering distinct shards of the same blob)
                cells.push(CellSpec {
                    blob_size: 10 * MIB,
                    blob_label: "10MiB",
                    d: 7,
                    layout,
                    rtt_ms,
                    mode: "multi_receiver",
                    enqueue_order: "simultaneous_enqueue",
                    fg_load,
                    reps: 2,
                });
            }
            // d=7 multi_target_seq (idle, rtt 0/50)
            if rtt_ms <= 50 {
                cells.push(CellSpec {
                    blob_size: 10 * MIB,
                    blob_label: "10MiB",
                    d: 7,
                    layout,
                    rtt_ms,
                    mode: "multi_target_seq",
                    enqueue_order: "seq_scan_enqueue",
                    fg_load: "idle",
                    reps: 2,
                });
            }
            // d=22 core anchors (idle & medium, both enqueue orders)
            for &enq in &["seq_scan_enqueue", "simultaneous_enqueue"] {
                cells.push(CellSpec {
                    blob_size: 10 * MIB,
                    blob_label: "10MiB",
                    d: 22,
                    layout,
                    rtt_ms,
                    mode: "multi_target_conc",
                    enqueue_order: enq,
                    fg_load: "idle",
                    reps: 1,
                });
            }
            if rtt_ms == 50 {
                cells.push(CellSpec {
                    blob_size: 10 * MIB,
                    blob_label: "10MiB",
                    d: 22,
                    layout,
                    rtt_ms,
                    mode: "multi_target_conc",
                    enqueue_order: "simultaneous_enqueue",
                    fg_load: "medium",
                    reps: 1,
                });
            }
        }
    }

    // 128 MiB anchor cells (single blob encoded & freed cleanly, 1 paired rep per cell)
    for &rtt_ms in &[0u64, 50, 100] {
        for &layout in &["contiguous", "scattered"] {
            cells.push(CellSpec {
                blob_size: 128 * MIB,
                blob_label: "128MiB",
                d: 1,
                layout,
                rtt_ms,
                mode: "single_target",
                enqueue_order: "simultaneous_enqueue",
                fg_load: "idle",
                reps: 1,
            });
            for &enq in &["seq_scan_enqueue", "simultaneous_enqueue"] {
                cells.push(CellSpec {
                    blob_size: 128 * MIB,
                    blob_label: "128MiB",
                    d: 7,
                    layout,
                    rtt_ms,
                    mode: "multi_target_conc",
                    enqueue_order: enq,
                    fg_load: if rtt_ms == 50 { "medium" } else { "idle" },
                    reps: 1,
                });
            }
        }
    }

    cells
}

async fn run_one_b0_cell(
    cell: &CellSpec,
    rep: usize,
    enc_cfg: &Arc<EncodingConfig>,
    committee: &Committee,
    active: &Arc<ActiveCommittees>,
    pairs: &Arc<Vec<SliverPair>>,
    metadata: &Arc<VerifiedBlobMetadataWithId>,
    csv_w: &mut BufWriter<File>,
) {
    let run_id = format!(
        "{}_d{}_{}_rtt{}_{}_{}_{}_r{}",
        cell.blob_label,
        cell.d,
        cell.layout,
        cell.rtt_ms,
        cell.mode,
        cell.enqueue_order,
        cell.fg_load,
        rep
    );
    let trace_rel = format!("traces/{run_id}.jsonl");
    let trace_path = PathBuf::from(OUT_BASE).join(&trace_rel);
    let seed = BASE_SEED
        ^ (cell.blob_size.wrapping_mul(0x9E37_79B9))
        ^ ((cell.d as u64) << 20)
        ^ ((cell.rtt_ms) << 12)
        ^ (if cell.layout == "scattered" { 1 << 40 } else { 0 })
        ^ (rep as u64);

    let missing_pairs = sample_missing_pairs(cell.d, cell.layout, seed);
    let rtt_samples = Arc::new(Mutex::new(Vec::<f64>::new()));
    let (services, helper_rss) = build_helpers(
        committee,
        enc_cfg,
        pairs,
        cell.rtt_ms,
        seed,
        Arc::clone(&rtt_samples),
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
                StaticLookupService(Arc::clone(active)),
                InProcFactory { services },
            )
            .await
            .expect("build committee service"),
    );

    // Build task list: each entry is (receiver_id, pair_index, sliver_type)
    let mut tasks: Vec<(String, SliverPairIndex, SliverType)> = Vec::new();
    match cell.enqueue_order {
        "seq_scan_enqueue" => {
            for (i, &p) in missing_pairs.iter().enumerate() {
                let recv = if cell.mode == "multi_receiver" {
                    format!("recv-{}", i % 4)
                } else {
                    "recv-0".to_string()
                };
                tasks.push((recv, SliverPairIndex(p), SliverType::Primary));
            }
            for (i, &p) in missing_pairs.iter().enumerate() {
                let recv = if cell.mode == "multi_receiver" {
                    format!("recv-{}", i % 4)
                } else {
                    "recv-0".to_string()
                };
                tasks.push((recv, SliverPairIndex(p), SliverType::Secondary));
            }
        }
        "simultaneous_enqueue" => {
            for (i, &p) in missing_pairs.iter().enumerate() {
                let recv = if cell.mode == "multi_receiver" {
                    format!("recv-{}", i % 4)
                } else {
                    "recv-0".to_string()
                };
                tasks.push((recv.clone(), SliverPairIndex(p), SliverType::Primary));
                tasks.push((recv, SliverPairIndex(p), SliverType::Secondary));
            }
        }
        other => panic!("unknown enqueue_order: {other}"),
    }

    // Start foreground load generator (fixed-rate read requests sharing the helper thread pool).
    let fg_stop = Arc::new(AtomicBool::new(false));
    let fg_latencies = Arc::new(Mutex::new(Vec::<f64>::new()));
    let fg_handle = if cell.fg_load == "medium" {
        let stop = Arc::clone(&fg_stop);
        let lats = Arc::clone(&fg_latencies);
        let rss_list = helper_rss.clone();
        let pairs_fg = Arc::clone(pairs);
        let meta_fg = Arc::clone(metadata);
        let enc_cfg_fg = Arc::clone(enc_cfg);
        let interval_ms = if cell.blob_size <= 16 * MIB { 20 } else { 50 };
        Some(tokio::spawn(async move {
            let mut idx = 0usize;
            while !stop.load(Ordering::Relaxed) {
                let mut svc = rss_list[idx % rss_list.len()].clone();
                let pair_idx = (idx * 10) % (N_SHARDS as usize);
                let target_pair = SliverPairIndex(((pair_idx + 1) % N_SHARDS as usize) as u16);
                let src_sliver = Arc::new(Sliver::Primary(pairs_fg[pair_idx].primary.clone()));
                let t0 = Instant::now();
                let _ = svc
                    .ready()
                    .await
                    .expect("fg ready")
                    .call(RecoverySymbolRequest {
                        blob_id: *meta_fg.blob_id(),
                        source_sliver: src_sliver,
                        encoding_type: EncodingType::RS2,
                        target_pair_index: target_pair,
                    })
                    .await
                    .expect("fg serve");
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if let Ok(mut g) = lats.lock() {
                    g.push(ms);
                }
                let _ = &enc_cfg_fg;
                idx += 1;
                tokio::time::sleep(Duration::from_millis(interval_ms)).await;
            }
        }))
    } else {
        None
    };

    recovery_trace::enable_trace_file(&trace_path).expect("enable trace");
    let cpu0 = cpu_core_sec();
    let wall0 = Instant::now();

    let mut total_bytes_recovered = 0usize;

    if cell.mode == "multi_target_seq" {
        for (recv_id, pair_idx, sliver_type) in &tasks {
            let target_idx = if sliver_type.is_primary() {
                pair_idx.to_sliver_index::<walrus_core::encoding::Primary>(enc_cfg.n_shards())
            } else {
                pair_idx.to_sliver_index::<walrus_core::encoding::Secondary>(enc_cfg.n_shards())
            };
            recovery_trace::emit(
                Some(recv_id.as_str()),
                Some(1),
                Some(metadata.blob_id().to_string()),
                None,
                RecoveryTraceEvent::ReceiverTaskStart {
                    receiver_id: recv_id.clone(),
                    target_pair_index: pair_idx.0,
                    target_sliver_index: target_idx.get(),
                    axis: if sliver_type.is_primary() { "primary" } else { "secondary" },
                    enqueue_order: cell.enqueue_order,
                },
            );
            let rec = cs
                .recover_sliver(Arc::clone(metadata), *pair_idx, *sliver_type, 1)
                .await
                .expect("recover ok");
            match (&rec, sliver_type) {
                (Sliver::Primary(p), SliverType::Primary) => {
                    assert_eq!(p, &pairs[pair_idx.0 as usize].primary);
                    total_bytes_recovered += p.symbols.data().len();
                }
                (Sliver::Secondary(s), SliverType::Secondary) => {
                    assert_eq!(s, &pairs[pair_idx.0 as usize].secondary);
                    total_bytes_recovered += s.symbols.data().len();
                }
                _ => panic!("axis mismatch"),
            }
        }
    } else {
        // Note: in `seq_scan_enqueue`, emit and spawn all Primary tasks before Secondary tasks
        // (matching ShardStorage's sequential scan order across axes).
        let futs: Vec<_> = tasks
            .iter()
            .map(|(recv_id, pair_idx, sliver_type)| {
                let cs = Arc::clone(&cs);
                let metadata = Arc::clone(metadata);
                let pairs = Arc::clone(pairs);
                let enc_cfg = Arc::clone(enc_cfg);
                let recv_id = recv_id.clone();
                let pair_idx = *pair_idx;
                let sliver_type = *sliver_type;
                let enq = cell.enqueue_order;
                async move {
                    let target_idx = if sliver_type.is_primary() {
                        pair_idx
                            .to_sliver_index::<walrus_core::encoding::Primary>(enc_cfg.n_shards())
                    } else {
                        pair_idx
                            .to_sliver_index::<walrus_core::encoding::Secondary>(enc_cfg.n_shards())
                    };
                    recovery_trace::emit(
                        Some(recv_id.as_str()),
                        Some(1),
                        Some(metadata.blob_id().to_string()),
                        None,
                        RecoveryTraceEvent::ReceiverTaskStart {
                            receiver_id: recv_id.clone(),
                            target_pair_index: pair_idx.0,
                            target_sliver_index: target_idx.get(),
                            axis: if sliver_type.is_primary() {
                                "primary"
                            } else {
                                "secondary"
                            },
                            enqueue_order: enq,
                        },
                    );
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
        let bytes_list = join_all(futs).await;
        total_bytes_recovered = bytes_list.into_iter().sum();
    }

    let wall_ms = wall0.elapsed().as_secs_f64() * 1e3;
    let cpu_sec = (cpu_core_sec() - cpu0).max(0.0);
    recovery_trace::flush_and_disable();

    fg_stop.store(true, Ordering::Relaxed);
    if let Some(h) = fg_handle {
        let _ = h.await;
    }

    let rtt_med = {
        let g = rtt_samples.lock().expect("rtt lock");
        median_ms(&g)
    };
    let (fg_reqs, fg_p50, fg_p95, fg_p99, fg_timeout_rate) = {
        let g = fg_latencies.lock().expect("fg lock");
        let n = g.len();
        if n == 0 {
            (0usize, 0.0, 0.0, 0.0, 0.0)
        } else {
            let timeouts = g.iter().filter(|&&v| v > FG_TIMEOUT_MS).count();
            (
                n,
                percentile_ms(&g, 0.50),
                percentile_ms(&g, 0.95),
                percentile_ms(&g, 0.99),
                timeouts as f64 / n as f64,
            )
        }
    };
    let throughput_mibs = if wall_ms > 0.0 {
        (total_bytes_recovered as f64 / (1024.0 * 1024.0)) / (wall_ms / 1e3)
    } else {
        0.0
    };
    let rss_mb = peak_rss_mb();
    let missing_str = missing_pairs
        .iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(";");

    writeln!(
        csv_w,
        "{run_id},{N_SHARDS},{},{},{},{},{rtt_med:.2},calibrated_rtt_inject,{},{},{},{rep},{seed:#x},{total_bytes_recovered},{wall_ms:.2},{throughput_mibs:.3},{cpu_sec:.4},{rss_mb:.1},{fg_reqs},{fg_p50:.2},{fg_p95:.2},{fg_p99:.2},{fg_timeout_rate:.4},{missing_str},{trace_rel}",
        cell.blob_label,
        cell.d,
        cell.layout,
        cell.rtt_ms,
        cell.mode,
        cell.enqueue_order,
        cell.fg_load,
    )
    .expect("write csv row");
    csv_w.flush().expect("flush");
    println!("[phase2a2] {run_id}: wall={wall_ms:.1}ms, rtt_med={rtt_med:.1}ms, cpu={cpu_sec:.3}s, rss={rss_mb:.0}MB, fg_p99={fg_p99:.1}ms");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn run_phase2a2_b0_core_matrix() {
    let out_dir = PathBuf::from(OUT_BASE);
    let results_dir = out_dir.join("results");
    let traces_dir = out_dir.join("traces");
    fs::create_dir_all(&results_dir).expect("results dir");
    fs::create_dir_all(&traces_dir).expect("traces dir");

    let csv_path = results_dir.join("b0_runs.csv");
    let mut csv_w = BufWriter::new(File::create(&csv_path).expect("create b0_runs.csv"));
    writeln!(
        csv_w,
        "run_id,n_shards,blob_label,d,layout,rtt_target_ms,rtt_measured_ms,rtt_mechanism,mode,enqueue_order,fg_load,rep,seed,recovered_bytes,shard_wall_ms,recovery_throughput_mibs,cpu_core_sec,peak_rss_mb,fg_reqs,fg_p50_ms,fg_p95_ms,fg_p99_ms,fg_timeout_rate,missing_pairs,trace_file"
    )
    .expect("header");

    let enc_cfg = Arc::new(EncodingConfig::new(NonZeroU16::new(N_SHARDS).expect("nz")));
    let config = enc_cfg.get_for_type(EncodingType::RS2);
    let (committee, active) = build_committee_100(BASE_SEED);
    let cells = build_core_matrix();

    // Group by blob size so only ONE encoded blob lives in memory at any time.
    for &(blob_size, blob_label) in &[(10 * MIB, "10MiB"), (128 * MIB, "128MiB")] {
        let matching: Vec<&CellSpec> = cells.iter().filter(|c| c.blob_size == blob_size).collect();
        if matching.is_empty() {
            continue;
        }
        println!(
            "[phase2a2] encoding {blob_label} blob (n_shards={N_SHARDS}, pre-rss={:.0}MB)...",
            peak_rss_mb()
        );
        let data = deterministic_bytes(blob_size as usize, BASE_SEED ^ blob_size);
        let (pairs, meta) = config.encode_with_metadata(data).expect("encode blob");
        let pairs = Arc::new(pairs);
        let meta = Arc::new(meta);
        println!(
            "[phase2a2] encoded {blob_label} (post-rss={:.0}MB), running {} cell configs...",
            peak_rss_mb(),
            matching.len()
        );

        for cell in matching {
            for rep in 0..cell.reps {
                run_one_b0_cell(
                    cell,
                    rep,
                    &enc_cfg,
                    &committee,
                    &active,
                    &pairs,
                    &meta,
                    &mut csv_w,
                )
                .await;
            }
        }
        drop(pairs);
        drop(meta);
    }

    println!("[phase2a2] done -> {}", csv_path.display());
}

fn iqr_ms(samples: &[f64]) -> f64 {
    percentile_ms(samples, 0.75) - percentile_ms(samples, 0.25)
}

fn min_f64(samples: &[f64]) -> f64 {
    samples
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(0.0)
}

fn max_f64(samples: &[f64]) -> f64 {
    samples.iter().copied().fold(0.0, f64::max)
}

fn min_raw_f64(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.iter().copied().fold(f64::INFINITY, f64::min)
}

fn max_raw_f64(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

#[derive(Clone, Debug)]
struct FgScheduleEntry {
    helper_idx: usize,
    pair_idx: usize,
    target_pair: SliverPairIndex,
}

fn build_fg_schedule(enc_cfg: &EncodingConfig, len: usize, seed: u64) -> Vec<FgScheduleEntry> {
    let mut rng = StdRng::seed_from_u64(seed);
    let n_shards = enc_cfg.n_shards().get() as usize;
    let k_primary = enc_cfg.get_for_type(EncodingType::RS2).n_source_symbols::<walrus_core::encoding::Primary>().get() as usize;
    // Choose secondary target indices in [k_primary, n_shards) so FG requests execute real RS
    // derivation on the shared Rayon pool (contending fairly with recovery traffic).
    let derived_span = n_shards.saturating_sub(k_primary).max(1);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let helper_idx = rng.gen_range(0..N_NODES);
        let pair_idx = rng.gen_range(0..n_shards);
        let target_sec_idx = k_primary + rng.gen_range(0..derived_span);
        let target_pair = walrus_core::SliverIndex(target_sec_idx as u16)
            .to_pair_index::<walrus_core::encoding::Secondary>(enc_cfg.n_shards());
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
    sched_lag_us: u64,
    service_lat_ms: f64,
    e2e_lat_ms: f64,
    timed_out: bool,
}

#[derive(Clone, Debug, Default)]
struct FgSummary {
    target_rps: u64,
    actual_rps: f64,
    dispatched: usize,
    completed: usize,
    completion_rate: f64,
    timeout_count: usize,
    timeout_rate: f64,
    sched_lag_p50_us: f64,
    sched_lag_p95_us: f64,
    sched_lag_max_us: f64,
    svc_p50_ms: f64,
    svc_p95_ms: f64,
    svc_p99_ms: f64,
    e2e_p50_ms: f64,
    e2e_p95_ms: f64,
    e2e_p99_ms: f64,
}

fn summarize_fg(samples: &[FgSample], dispatch_span_sec: f64, target_rps: u64) -> FgSummary {
    let n = samples.len();
    if n == 0 {
        return FgSummary {
            target_rps,
            ..Default::default()
        };
    }
    let lags: Vec<f64> = samples.iter().map(|s| s.sched_lag_us as f64).collect();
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
    let timeout_count = samples.iter().filter(|s| s.timed_out).count();
    let completed = n - timeout_count;
    let svc_ref = if svc_ok.is_empty() {
        samples.iter().map(|s| s.service_lat_ms).collect::<Vec<_>>()
    } else {
        svc_ok
    };
    let e2e_ref = if e2e_ok.is_empty() {
        samples.iter().map(|s| s.e2e_lat_ms).collect::<Vec<_>>()
    } else {
        e2e_ok
    };
    FgSummary {
        target_rps,
        actual_rps: if dispatch_span_sec > 0.0 {
            n as f64 / dispatch_span_sec
        } else {
            0.0
        },
        dispatched: n,
        completed,
        completion_rate: completed as f64 / n as f64,
        timeout_count,
        timeout_rate: timeout_count as f64 / n as f64,
        sched_lag_p50_us: percentile_ms(&lags, 0.50),
        sched_lag_p95_us: percentile_ms(&lags, 0.95),
        sched_lag_max_us: max_f64(&lags),
        svc_p50_ms: percentile_ms(&svc_ref, 0.50),
        svc_p95_ms: percentile_ms(&svc_ref, 0.95),
        svc_p99_ms: percentile_ms(&svc_ref, 0.99),
        e2e_p50_ms: percentile_ms(&e2e_ref, 0.50),
        e2e_p95_ms: percentile_ms(&e2e_ref, 0.95),
        e2e_p99_ms: percentile_ms(&e2e_ref, 0.99),
    }
}

/// Phase 2A-2 v2 helper builder enforcing the unified `unavailable_missing_pairs` fault model
/// and returning the full deterministic 100-node RTT table.
#[allow(clippy::too_many_arguments)]
fn build_helpers_v2(
    committee: &Committee,
    enc_cfg: &Arc<EncodingConfig>,
    pairs: &Arc<Vec<SliverPair>>,
    target_rtt_ms: u64,
    rtt_seed: u64,
    missing_pairs: &Arc<HashSet<u16>>,
    fault_model: &str,
    rtt_samples: Arc<Mutex<Vec<f64>>>,
    missing_syms_served: Arc<AtomicUsize>,
    self_target_syms_served: Arc<AtomicUsize>,
    max_cache_per_helper: u64,
) -> (
    HashMap<PublicKey, BoxCloneService<Request, Response, NodeServiceError>>,
    Vec<RecoverySymbolService>,
    Vec<f64>,
) {
    let shared_rayon = Arc::new(
        RayonThreadPoolBuilder::new()
            .num_threads(8)
            .thread_name(|i| format!("b0v2-worker-{i}"))
            .build()
            .expect("rayon pool"),
    );

    let mut services = HashMap::with_capacity(committee.members().len());
    let mut helper_rss = Vec::with_capacity(committee.members().len());
    let mut node_rtts_ms = Vec::with_capacity(committee.members().len());
    let block_missing = fault_model == FAULT_MODEL_UNAVAILABLE;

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
        .with_request_origin("recovery");
        helper_rss.push(rss.clone());

        let pairs = Arc::clone(pairs);
        let shard_ids = member.shard_ids.clone();
        let enc_cfg = Arc::clone(enc_cfg);
        let rtt_samples = Arc::clone(&rtt_samples);
        let missing_pairs = Arc::clone(missing_pairs);
        let missing_syms_served = Arc::clone(&missing_syms_served);
        let self_target_syms_served = Arc::clone(&self_target_syms_served);
        let node_delay_ms = node_rtt_ms(target_rtt_ms, node_idx, rtt_seed);
        node_rtts_ms.push(node_delay_ms);

        let svc = tower::util::service_fn(move |req: Request| {
            let pairs = Arc::clone(&pairs);
            let rss = rss.clone();
            let shard_ids = shard_ids.clone();
            let enc_cfg = Arc::clone(&enc_cfg);
            let rtt_samples = Arc::clone(&rtt_samples);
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
                        let req_t0 = Instant::now();
                        if node_delay_ms > 0.0 {
                            tokio::time::sleep(Duration::from_secs_f64(node_delay_ms * 0.5e-3))
                                .await;
                        }
                        let target_pair = if target_type == SliverType::Primary {
                            target_index.to_pair_index::<walrus_core::encoding::Primary>(
                                enc_cfg.n_shards(),
                            )
                        } else {
                            target_index.to_pair_index::<walrus_core::encoding::Secondary>(
                                enc_cfg.n_shards(),
                            )
                        };
                        let mut out = Vec::with_capacity(shard_ids.len());
                        for &sid in &shard_ids {
                            let pair_idx =
                                sid.to_pair_index(enc_cfg.n_shards(), metadata.blob_id());
                            if block_missing && missing_pairs.contains(&pair_idx.0) {
                                // Unified `unavailable_missing_pairs` fault model: neither axis
                                // of a missing pair may serve recovery symbols.
                                continue;
                            }
                            let expected_sym_id = match target_type {
                                SliverType::Primary => walrus_core::SymbolId::new(
                                    target_index,
                                    pair_idx.to_sliver_index::<walrus_core::encoding::Secondary>(
                                        enc_cfg.n_shards(),
                                    ),
                                ),
                                SliverType::Secondary => walrus_core::SymbolId::new(
                                    pair_idx.to_sliver_index::<walrus_core::encoding::Primary>(
                                        enc_cfg.n_shards(),
                                    ),
                                    target_index,
                                ),
                            };
                            let requested_by_filter = match filter.id_filter() {
                                walrus_storage_node_client::SymbolIdFilter::Ids(ids) => {
                                    ids.contains(&expected_sym_id)
                                }
                                walrus_storage_node_client::SymbolIdFilter::Recovers {
                                    target_sliver,
                                    target_type: ft,
                                } => *target_sliver == target_index && *ft == target_type,
                            };
                            if !requested_by_filter {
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
                        let meas_ms = req_t0.elapsed().as_secs_f64() * 1e3;
                        if let Ok(mut g) = rtt_samples.lock() {
                            g.push(meas_ms);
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

    (services, helper_rss, node_rtts_ms)
}

async fn run_open_loop_fg(
    helper_rss: Vec<RecoverySymbolService>,
    fg_pairs: Arc<Vec<SliverPair>>,
    fg_meta: Arc<VerifiedBlobMetadataWithId>,
    fg_schedule: Arc<Vec<FgScheduleEntry>>,
    min_samples: usize,
    interval_us: u64,
    fg_all_done: Arc<AtomicBool>,
) -> (FgSummary, f64) {
    let fg_rss: Vec<RecoverySymbolService> = helper_rss
        .into_iter()
        .map(|s| s.with_request_origin("foreground"))
        .collect();
    let mut ticker = tokio::time::interval(Duration::from_micros(interval_us));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Burst);

    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(min_samples);
    let mut last_submit_at = t0;
    for seq in 0..min_samples {
        ticker.tick().await;
        let scheduled_at = t0 + Duration::from_micros(seq as u64 * interval_us);
        let actual_submit_at = Instant::now();
        last_submit_at = actual_submit_at;
        let sched_lag_us = actual_submit_at
            .saturating_duration_since(scheduled_at)
            .as_micros() as u64;
        let entry = fg_schedule[seq % fg_schedule.len()].clone();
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
            let res = tokio::time::timeout(Duration::from_secs_f64(FG_TIMEOUT_MS * 1e-3), fut).await;
            let done_at = Instant::now();
            FgSample {
                sched_lag_us,
                service_lat_ms: done_at.saturating_duration_since(actual_submit_at).as_secs_f64()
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
    (
        summarize_fg(&samples, dispatch_span_sec, FG_TARGET_RPS),
        dispatch_span_sec,
    )
}

async fn execute_recovery_wave(
    cs: &Arc<NodeCommitteeService<BoxCloneService<Request, Response, NodeServiceError>>>,
    tasks: &[(String, SliverPairIndex, SliverType)],
    mode: &str,
    enqueue_order: &str,
    metadata: &Arc<VerifiedBlobMetadataWithId>,
    pairs: &Arc<Vec<SliverPair>>,
    enc_cfg: &Arc<EncodingConfig>,
    emit_task_events: bool,
) -> usize {
    if mode == "multi_target_seq" {
        let mut total = 0usize;
        for (recv_id, pair_idx, sliver_type) in tasks {
            if emit_task_events {
                let target_idx = if sliver_type.is_primary() {
                    pair_idx.to_sliver_index::<walrus_core::encoding::Primary>(enc_cfg.n_shards())
                } else {
                    pair_idx.to_sliver_index::<walrus_core::encoding::Secondary>(enc_cfg.n_shards())
                };
                recovery_trace::emit(
                    Some(recv_id.as_str()),
                    Some(1),
                    Some(metadata.blob_id().to_string()),
                    None,
                    RecoveryTraceEvent::ReceiverTaskStart {
                        receiver_id: recv_id.clone(),
                        target_pair_index: pair_idx.0,
                        target_sliver_index: target_idx.get(),
                        axis: if sliver_type.is_primary() {
                            "primary"
                        } else {
                            "secondary"
                        },
                        enqueue_order: match enqueue_order {
                            "seq_scan_enqueue" => "seq_scan_enqueue",
                            _ => "simultaneous_enqueue",
                        },
                    },
                );
            }
            let rec = cs
                .recover_sliver(Arc::clone(metadata), *pair_idx, *sliver_type, 1)
                .await
                .expect("recover ok");
            match (&rec, *sliver_type) {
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
            .map(|(recv_id, pair_idx, sliver_type)| {
                let cs = Arc::clone(cs);
                let metadata = Arc::clone(metadata);
                let pairs = Arc::clone(pairs);
                let enc_cfg = Arc::clone(enc_cfg);
                let recv_id = recv_id.clone();
                let pair_idx = *pair_idx;
                let sliver_type = *sliver_type;
                let enq = if enqueue_order == "seq_scan_enqueue" {
                    "seq_scan_enqueue"
                } else {
                    "simultaneous_enqueue"
                };
                async move {
                    if emit_task_events {
                        let target_idx = if sliver_type.is_primary() {
                            pair_idx.to_sliver_index::<walrus_core::encoding::Primary>(
                                enc_cfg.n_shards(),
                            )
                        } else {
                            pair_idx.to_sliver_index::<walrus_core::encoding::Secondary>(
                                enc_cfg.n_shards(),
                            )
                        };
                        recovery_trace::emit(
                            Some(recv_id.as_str()),
                            Some(1),
                            Some(metadata.blob_id().to_string()),
                            None,
                            RecoveryTraceEvent::ReceiverTaskStart {
                                receiver_id: recv_id.clone(),
                                target_pair_index: pair_idx.0,
                                target_sliver_index: target_idx.get(),
                                axis: if sliver_type.is_primary() {
                                    "primary"
                                } else {
                                    "secondary"
                                },
                                enqueue_order: enq,
                            },
                        );
                    }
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

fn build_v2_validation_slice() -> Vec<CellSpec> {
    let mut cells = Vec::new();
    for &rtt_ms in &[0u64, 50] {
        for &layout in &["contiguous", "scattered"] {
            for &fg_load in &["idle", "medium"] {
                for &enq in &["seq_scan_enqueue", "simultaneous_enqueue"] {
                    cells.push(CellSpec {
                        blob_size: 10 * MIB,
                        blob_label: "10MiB",
                        d: 7,
                        layout,
                        rtt_ms,
                        mode: "multi_target_conc",
                        enqueue_order: enq,
                        fg_load,
                        reps: 2,
                    });
                }
                cells.push(CellSpec {
                    blob_size: 10 * MIB,
                    blob_label: "10MiB",
                    d: 7,
                    layout,
                    rtt_ms,
                    mode: "multi_receiver",
                    enqueue_order: "simultaneous_enqueue",
                    fg_load,
                    reps: 2,
                });
                cells.push(CellSpec {
                    blob_size: 10 * MIB,
                    blob_label: "10MiB",
                    d: 7,
                    layout,
                    rtt_ms,
                    mode: "multi_target_seq",
                    enqueue_order: "seq_scan_enqueue",
                    fg_load,
                    reps: 2,
                });
            }
        }
    }
    cells
}

#[allow(clippy::too_many_arguments)]
async fn run_one_v2_cell(
    cell: &CellSpec,
    rep: usize,
    enc_cfg: &Arc<EncodingConfig>,
    committee: &Committee,
    active: &Arc<ActiveCommittees>,
    pairs: &Arc<Vec<SliverPair>>,
    metadata: &Arc<VerifiedBlobMetadataWithId>,
    fg_pairs: &Arc<Vec<SliverPair>>,
    fg_meta: &Arc<VerifiedBlobMetadataWithId>,
    fg_schedule: &Arc<Vec<FgScheduleEntry>>,
    runs_w: &mut BufWriter<File>,
    fg_w: &mut BufWriter<File>,
) {
    let run_id = format!(
        "v2_{}_d{}_{}_rtt{}_{}_{}_{}_r{}",
        cell.blob_label,
        cell.d,
        cell.layout,
        cell.rtt_ms,
        cell.mode,
        cell.enqueue_order,
        cell.fg_load,
        rep
    );
    let trace_rel = format!("traces/{run_id}.jsonl");
    let trace_path = PathBuf::from(OUT_BASE_V2).join(&trace_rel);

    // Paired fairness: seed depends ONLY on (blob_size, d, rtt_ms, layout, rep), NOT on mode,
    // enqueue_order, or fg_load.
    let seed = BASE_SEED
        ^ (cell.blob_size.wrapping_mul(0x9E37_79B9))
        ^ ((cell.d as u64) << 20)
        ^ ((cell.rtt_ms) << 12)
        ^ (if cell.layout == "scattered" { 1 << 40 } else { 0 })
        ^ (rep as u64);

    let missing_pairs = sample_missing_pairs(cell.d, cell.layout, seed);
    let missing_set = Arc::new(missing_pairs.iter().copied().collect::<HashSet<u16>>());
    let rtt_samples = Arc::new(Mutex::new(Vec::<f64>::new()));
    let missing_syms_served = Arc::new(AtomicUsize::new(0));
    let self_target_syms_served = Arc::new(AtomicUsize::new(0));

    let (services, helper_rss, node_rtts_ms) = build_helpers_v2(
        committee,
        enc_cfg,
        pairs,
        cell.rtt_ms,
        seed,
        &missing_set,
        FAULT_MODEL_UNAVAILABLE,
        Arc::clone(&rtt_samples),
        Arc::clone(&missing_syms_served),
        Arc::clone(&self_target_syms_served),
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
                StaticLookupService(Arc::clone(active)),
                InProcFactory { services },
            )
            .await
            .expect("build committee service"),
    );

    let mut tasks: Vec<(String, SliverPairIndex, SliverType)> = Vec::new();
    match cell.enqueue_order {
        "seq_scan_enqueue" => {
            for (i, &p) in missing_pairs.iter().enumerate() {
                let recv = if cell.mode == "multi_receiver" {
                    format!("recv-{}", i % 4)
                } else {
                    "recv-0".to_string()
                };
                tasks.push((recv, SliverPairIndex(p), SliverType::Primary));
            }
            for (i, &p) in missing_pairs.iter().enumerate() {
                let recv = if cell.mode == "multi_receiver" {
                    format!("recv-{}", i % 4)
                } else {
                    "recv-0".to_string()
                };
                tasks.push((recv, SliverPairIndex(p), SliverType::Secondary));
            }
        }
        "simultaneous_enqueue" => {
            for (i, &p) in missing_pairs.iter().enumerate() {
                let recv = if cell.mode == "multi_receiver" {
                    format!("recv-{}", i % 4)
                } else {
                    "recv-0".to_string()
                };
                tasks.push((recv.clone(), SliverPairIndex(p), SliverType::Primary));
                tasks.push((recv, SliverPairIndex(p), SliverType::Secondary));
            }
        }
        other => panic!("unknown enqueue_order: {other}"),
    }

    // Ensure cold initial cache state across all helpers before wave 0.
    for h in &helper_rss {
        h.clear_cache_for_test();
    }

    let fg_all_done = Arc::new(AtomicBool::new(cell.fg_load != "medium"));
    let fg_handle = if cell.fg_load == "medium" {
        Some(tokio::spawn(run_open_loop_fg(
            helper_rss.clone(),
            Arc::clone(fg_pairs),
            Arc::clone(fg_meta),
            Arc::clone(fg_schedule),
            FG_MIN_SAMPLES,
            FG_INTERVAL_US,
            Arc::clone(&fg_all_done),
        )))
    } else {
        None
    };

    recovery_trace::enable_trace_file(&trace_path).expect("enable trace");
    recovery_trace::emit(
        None,
        Some(1),
        Some(metadata.blob_id().to_string()),
        None,
        RecoveryTraceEvent::RunNetworkProfile {
            run_id: run_id.clone(),
            harness_scope: HARNESS_SCOPE,
            fault_model: FAULT_MODEL_UNAVAILABLE,
            rtt_mechanism: RTT_MECHANISM,
            n_shards: N_SHARDS,
            n_nodes: N_NODES,
            seed,
            rtt_target_ms: cell.rtt_ms,
            missing_pairs: missing_pairs.clone(),
            node_rtt_ms: node_rtts_ms,
        },
    );

    let cpu0 = cpu_core_sec();
    let wall0 = Instant::now();
    let total_bytes_recovered = execute_recovery_wave(
        &cs,
        &tasks,
        cell.mode,
        cell.enqueue_order,
        metadata,
        pairs,
        enc_cfg,
        true,
    )
    .await;
    let wall_ms = wall0.elapsed().as_secs_f64() * 1e3;
    let cpu_sec = (cpu_core_sec() - cpu0).max(0.0);
    recovery_trace::flush_and_disable();

    let mut recovery_waves = 1usize;
    while !fg_all_done.load(Ordering::Acquire) {
        for h in &helper_rss {
            h.clear_cache_for_test();
        }
        let wave_bytes = execute_recovery_wave(
            &cs,
            &tasks,
            cell.mode,
            cell.enqueue_order,
            metadata,
            pairs,
            enc_cfg,
            false,
        )
        .await;
        assert_eq!(wave_bytes, total_bytes_recovered);
        recovery_waves += 1;
    }

    let (fg_sum, fg_dispatch_sec) = if let Some(h) = fg_handle {
        h.await.expect("fg join")
    } else {
        (FgSummary::default(), 0.0)
    };

    let missing_served = missing_syms_served.load(Ordering::Relaxed);
    let self_served = self_target_syms_served.load(Ordering::Relaxed);
    assert_eq!(
        missing_served, 0,
        "{run_id}: missing pair returned {missing_served} symbols under {FAULT_MODEL_UNAVAILABLE}"
    );
    assert_eq!(
        self_served, 0,
        "{run_id}: target self pair returned {self_served} symbols under {FAULT_MODEL_UNAVAILABLE}"
    );

    let rtt_med = {
        let g = rtt_samples.lock().expect("rtt lock");
        median_ms(&g)
    };
    let throughput_mibs = if wall_ms > 0.0 {
        (total_bytes_recovered as f64 / (1024.0 * 1024.0)) / (wall_ms / 1e3)
    } else {
        0.0
    };
    let rss_mb = peak_rss_mb();
    let missing_str = missing_pairs
        .iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(";");

    writeln!(
        runs_w,
        "{run_id},{HARNESS_SCOPE},{FAULT_MODEL_UNAVAILABLE},{N_SHARDS},{},{},{},{},{rtt_med:.2},{RTT_MECHANISM},{},{},{},{rep},{seed:#x},{total_bytes_recovered},{wall_ms:.2},{throughput_mibs:.3},{cpu_sec:.4},{rss_mb:.1},{recovery_waves},{missing_served},{self_served},{},{},{:.2},{:.2},{:.2},{:.4},{missing_str},{trace_rel}",
        cell.blob_label,
        cell.d,
        cell.layout,
        cell.rtt_ms,
        cell.mode,
        cell.enqueue_order,
        cell.fg_load,
        fg_sum.dispatched,
        fg_sum.completed,
        fg_sum.svc_p50_ms,
        fg_sum.svc_p95_ms,
        fg_sum.svc_p99_ms,
        fg_sum.timeout_rate,
    )
    .expect("write v2 b0_runs row");
    runs_w.flush().expect("flush b0_runs");

    if cell.fg_load == "medium" {
        assert!(
            fg_sum.dispatched >= FG_MIN_SAMPLES,
            "{run_id}: insufficient FG samples: {}",
            fg_sum.dispatched
        );
        writeln!(
            fg_w,
            "{run_id},{HARNESS_SCOPE},{FAULT_MODEL_UNAVAILABLE},{},{},{},{},{},{rep},{recovery_waves},{:.3},{},{:.2},{},{},{:.4},{},{:.4},{:.1},{:.1},{:.1},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
            cell.blob_label,
            cell.d,
            cell.layout,
            cell.rtt_ms,
            cell.mode,
            fg_dispatch_sec,
            fg_sum.target_rps,
            fg_sum.actual_rps,
            fg_sum.dispatched,
            fg_sum.completed,
            fg_sum.completion_rate,
            fg_sum.timeout_count,
            fg_sum.timeout_rate,
            fg_sum.sched_lag_p50_us,
            fg_sum.sched_lag_p95_us,
            fg_sum.sched_lag_max_us,
            fg_sum.svc_p50_ms,
            fg_sum.svc_p95_ms,
            fg_sum.svc_p99_ms,
            fg_sum.e2e_p50_ms,
            fg_sum.e2e_p95_ms,
            fg_sum.e2e_p99_ms,
        )
        .expect("write v2 fg_qos row");
        fg_w.flush().expect("flush fg_qos");
    }

    println!(
        "[phase2a2-v2] {run_id}: wall={wall_ms:.1}ms, waves={recovery_waves}, miss_sym={missing_served}, rtt_med={rtt_med:.1}ms, fg_n={}, fg_rps={:.1}, fg_e2e_p99={:.2}ms, fg_to={:.4}",
        fg_sum.dispatched, fg_sum.actual_rps, fg_sum.e2e_p99_ms, fg_sum.timeout_rate
    );
}

/// Phase 2A-2 v2 validation slice (`10 MiB`, `d=7`, `RTT in {0, 50} ms`,
/// `unavailable_missing_pairs`, unbiased full 100-node RTT profile, true open-loop FG >= 1000).
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn run_phase2a2_v2_validation_slice() {
    let out_dir = PathBuf::from(OUT_BASE_V2);
    let results_dir = out_dir.join("results");
    let traces_dir = out_dir.join("traces");
    fs::create_dir_all(&results_dir).expect("v2 results dir");
    fs::create_dir_all(&traces_dir).expect("v2 traces dir");

    let runs_csv = results_dir.join("b0_runs.csv");
    let fg_csv = results_dir.join("fg_qos_metrics.csv");
    let mut runs_w = BufWriter::new(File::create(&runs_csv).expect("create v2 b0_runs.csv"));
    let mut fg_w = BufWriter::new(File::create(&fg_csv).expect("create v2 fg_qos_metrics.csv"));

    writeln!(
        runs_w,
        "run_id,harness_scope,fault_model,n_shards,blob_label,d,layout,rtt_target_ms,rtt_measured_ms,rtt_mechanism,mode,enqueue_order,fg_load,rep,seed,recovered_bytes,shard_wall_ms,recovery_throughput_mibs,cpu_core_sec,peak_rss_mb,recovery_waves,missing_syms_served,self_target_syms_served,fg_dispatched,fg_completed,fg_svc_p50_ms,fg_svc_p95_ms,fg_svc_p99_ms,fg_timeout_rate,missing_pairs,trace_file"
    )
    .expect("runs header");
    writeln!(
        fg_w,
        "run_id,harness_scope,fault_model,blob_label,d,layout,rtt_target_ms,mode,rep,recovery_waves,fg_dispatch_sec,fg_target_rps,fg_actual_rps,fg_dispatched,fg_completed,fg_completion_rate,fg_timeout_count,fg_timeout_rate,fg_sched_lag_p50_us,fg_sched_lag_p95_us,fg_sched_lag_max_us,fg_svc_p50_ms,fg_svc_p95_ms,fg_svc_p99_ms,fg_e2e_p50_ms,fg_e2e_p95_ms,fg_e2e_p99_ms"
    )
    .expect("fg header");

    let enc_cfg = Arc::new(EncodingConfig::new(NonZeroU16::new(N_SHARDS).expect("nz")));
    let config = enc_cfg.get_for_type(EncodingType::RS2);
    let (committee, active) = build_committee_100(BASE_SEED);

    println!("[phase2a2-v2] encoding recovery blob (10 MiB) and dedicated FG blob (10 MiB)...");
    let rec_data = deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ (10 * MIB));
    let (pairs, meta) = config.encode_with_metadata(rec_data).expect("encode rec blob");
    let pairs = Arc::new(pairs);
    let meta = Arc::new(meta);

    let fg_data = deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ 0xF0FE_0001);
    let (fg_pairs, fg_meta) = config.encode_with_metadata(fg_data).expect("encode fg blob");
    let fg_pairs = Arc::new(fg_pairs);
    let fg_meta = Arc::new(fg_meta);
    let fg_schedule = Arc::new(build_fg_schedule(&enc_cfg, FG_SCHEDULE_LEN, BASE_SEED ^ 0xF0FE_0002));

    // 1. Standalone no-recovery open-loop foreground baseline (2 reps x >= 1,000 samples).
    for rep in 0..2usize {
        let run_id = format!("v2_fg_baseline_no_recovery_r{rep}");
        let empty_missing = Arc::new(HashSet::<u16>::new());
        let rtt_samples = Arc::new(Mutex::new(Vec::<f64>::new()));
        let missing_syms = Arc::new(AtomicUsize::new(0));
        let self_syms = Arc::new(AtomicUsize::new(0));
        let (_services, helper_rss, _node_rtts) = build_helpers_v2(
            &committee,
            &enc_cfg,
            &pairs,
            0,
            BASE_SEED ^ (rep as u64),
            &empty_missing,
            FAULT_MODEL_UNAVAILABLE,
            rtt_samples,
            missing_syms,
            self_syms,
            64,
        );
        for h in &helper_rss {
            h.clear_cache_for_test();
        }
        let fg_all_done = Arc::new(AtomicBool::new(false));
        let (fg_sum, fg_dispatch_sec) = run_open_loop_fg(
            helper_rss,
            Arc::clone(&fg_pairs),
            Arc::clone(&fg_meta),
            Arc::clone(&fg_schedule),
            FG_MIN_SAMPLES,
            FG_INTERVAL_US,
            fg_all_done,
        )
        .await;
        assert!(fg_sum.dispatched >= FG_MIN_SAMPLES);
        writeln!(
            fg_w,
            "{run_id},{HARNESS_SCOPE},{FAULT_MODEL_UNAVAILABLE},10MiB,0,none,0,fg_baseline_no_recovery,{rep},0,{:.3},{},{:.2},{},{},{:.4},{},{:.4},{:.1},{:.1},{:.1},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}",
            fg_dispatch_sec,
            fg_sum.target_rps,
            fg_sum.actual_rps,
            fg_sum.dispatched,
            fg_sum.completed,
            fg_sum.completion_rate,
            fg_sum.timeout_count,
            fg_sum.timeout_rate,
            fg_sum.sched_lag_p50_us,
            fg_sum.sched_lag_p95_us,
            fg_sum.sched_lag_max_us,
            fg_sum.svc_p50_ms,
            fg_sum.svc_p95_ms,
            fg_sum.svc_p99_ms,
            fg_sum.e2e_p50_ms,
            fg_sum.e2e_p95_ms,
            fg_sum.e2e_p99_ms,
        )
        .expect("write baseline fg row");
        fg_w.flush().expect("flush fg");
        println!(
            "[phase2a2-v2] {run_id}: n={}, rps={:.1}, lag_p95={:.1}us, svc_p99={:.2}ms, e2e_p99={:.2}ms, to={:.4}",
            fg_sum.dispatched,
            fg_sum.actual_rps,
            fg_sum.sched_lag_p95_us,
            fg_sum.svc_p99_ms,
            fg_sum.e2e_p99_ms,
            fg_sum.timeout_rate
        );
    }

    // 2. Validation slice cells (64 runs: 32 idle + 32 medium).
    let cells = build_v2_validation_slice();
    println!("[phase2a2-v2] running {} cell configs...", cells.len());
    for cell in &cells {
        for rep in 0..cell.reps {
            run_one_v2_cell(
                cell,
                rep,
                &enc_cfg,
                &committee,
                &active,
                &pairs,
                &meta,
                &fg_pairs,
                &fg_meta,
                &fg_schedule,
                &mut runs_w,
                &mut fg_w,
            )
            .await;
        }
    }
    println!(
        "[phase2a2-v2] done -> {} & {}",
        runs_csv.display(),
        fg_csv.display()
    );
}

/// Phase 2A-2 paired trace-OFF vs trace-ON overhead calibration on the actual 100-node
/// `NodeCommitteeService` harness (`10 MiB`, `unavailable_missing_pairs`).
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn bench_trace_overhead_2a2() {
    let results_dir = PathBuf::from(OUT_BASE_V2).join("results");
    fs::create_dir_all(&results_dir).expect("v2 results dir");
    let csv_path = results_dir.join("trace_overhead_2a2.csv");
    let mut w = BufWriter::new(File::create(&csv_path).expect("create trace_overhead_2a2.csv"));
    writeln!(
        w,
        "harness_scope,fault_model,config,blob_label,d,rtt_target_ms,mode,n_reps,off_med_ms,off_p95_ms,off_min_ms,off_max_ms,off_iqr_ms,on_med_ms,on_p95_ms,on_min_ms,on_max_ms,on_iqr_ms,delta_med_ms,overhead_pct,pair_delta_min_pct,pair_delta_max_pct,pair_delta_iqr_pct"
    )
    .expect("header");

    let scratch_trace = PathBuf::from("/tmp/phase2a2_v2_overhead_probe.jsonl");
    let enc_cfg = Arc::new(EncodingConfig::new(NonZeroU16::new(N_SHARDS).expect("nz")));
    let config = enc_cfg.get_for_type(EncodingType::RS2);
    let (committee, active) = build_committee_100(BASE_SEED);
    let rec_data = deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ (10 * MIB));
    let (pairs, meta) = config.encode_with_metadata(rec_data).expect("encode blob");
    let pairs = Arc::new(pairs);
    let meta = Arc::new(meta);
    let reps = 15usize;

    for &(cfg_name, d, rtt_ms, mode) in &[
        ("d1_rtt0_single", 1usize, 0u64, "single_target"),
        ("d1_rtt50_single", 1usize, 50u64, "single_target"),
        ("d7_rtt0_conc", 7usize, 0u64, "multi_target_conc"),
        ("d7_rtt50_conc", 7usize, 50u64, "multi_target_conc"),
    ] {
        let mut off_samples = Vec::with_capacity(reps);
        let mut on_samples = Vec::with_capacity(reps);
        let mut pair_deltas_pct = Vec::with_capacity(reps);

        for round in 0..reps {
            let seed = BASE_SEED ^ 0x0A22_0000 ^ ((d as u64) << 16) ^ (rtt_ms << 8) ^ (round as u64);
            let missing_pairs = sample_missing_pairs(d, "scattered", seed);
            let missing_set = Arc::new(missing_pairs.iter().copied().collect::<HashSet<u16>>());
            let mut tasks: Vec<(String, SliverPairIndex, SliverType)> = Vec::new();
            for &p in &missing_pairs {
                tasks.push(("recv-0".to_string(), SliverPairIndex(p), SliverType::Primary));
                tasks.push(("recv-0".to_string(), SliverPairIndex(p), SliverType::Secondary));
            }

            let order: [bool; 2] = if round % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            let mut off_ms = 0.0;
            let mut on_ms = 0.0;

            for &trace_on in &order {
                let rtt_samples = Arc::new(Mutex::new(Vec::<f64>::new()));
                let missing_syms = Arc::new(AtomicUsize::new(0));
                let self_syms = Arc::new(AtomicUsize::new(0));
                let (services, helper_rss, node_rtts_ms) = build_helpers_v2(
                    &committee,
                    &enc_cfg,
                    &pairs,
                    rtt_ms,
                    seed,
                    &missing_set,
                    FAULT_MODEL_UNAVAILABLE,
                    rtt_samples,
                    missing_syms,
                    self_syms,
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
                for h in &helper_rss {
                    h.clear_cache_for_test();
                }

                if trace_on {
                    recovery_trace::enable_trace_file(&scratch_trace).expect("enable trace");
                    recovery_trace::emit(
                        None,
                        Some(1),
                        Some(meta.blob_id().to_string()),
                        None,
                        RecoveryTraceEvent::RunNetworkProfile {
                            run_id: format!("overhead_{cfg_name}_r{round}"),
                            harness_scope: HARNESS_SCOPE,
                            fault_model: FAULT_MODEL_UNAVAILABLE,
                            rtt_mechanism: RTT_MECHANISM,
                            n_shards: N_SHARDS,
                            n_nodes: N_NODES,
                            seed,
                            rtt_target_ms: rtt_ms,
                            missing_pairs: missing_pairs.clone(),
                            node_rtt_ms: node_rtts_ms,
                        },
                    );
                } else {
                    recovery_trace::flush_and_disable();
                }

                let t0 = Instant::now();
                let _ = execute_recovery_wave(
                    &cs,
                    &tasks,
                    mode,
                    "simultaneous_enqueue",
                    &meta,
                    &pairs,
                    &enc_cfg,
                    trace_on,
                )
                .await;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

                if trace_on {
                    recovery_trace::flush_and_disable();
                    on_ms = elapsed_ms;
                } else {
                    off_ms = elapsed_ms;
                }
            }

            off_samples.push(off_ms);
            on_samples.push(on_ms);
            if off_ms > 0.0 {
                pair_deltas_pct.push((on_ms - off_ms) / off_ms * 100.0);
            }
        }

        let off_med = median_ms(&off_samples);
        let on_med = median_ms(&on_samples);
        let delta_med = on_med - off_med;
        let overhead_pct = if off_med > 0.0 {
            delta_med / off_med * 100.0
        } else {
            0.0
        };
        writeln!(
            w,
            "{HARNESS_SCOPE},{FAULT_MODEL_UNAVAILABLE},{cfg_name},10MiB,{d},{rtt_ms},{mode},{reps},{off_med:.3},{:.3},{:.3},{:.3},{:.3},{on_med:.3},{:.3},{:.3},{:.3},{:.3},{delta_med:.3},{overhead_pct:.2},{:.2},{:.2},{:.2}",
            percentile_ms(&off_samples, 0.95),
            min_f64(&off_samples),
            max_f64(&off_samples),
            iqr_ms(&off_samples),
            percentile_ms(&on_samples, 0.95),
            min_f64(&on_samples),
            max_f64(&on_samples),
            iqr_ms(&on_samples),
            min_raw_f64(&pair_deltas_pct),
            max_raw_f64(&pair_deltas_pct),
            percentile_ms(&pair_deltas_pct, 0.75) - percentile_ms(&pair_deltas_pct, 0.25),
        )
        .expect("write overhead row");
        w.flush().expect("flush");
        println!(
            "[overhead-2a2] {cfg_name}: off_med={off_med:.2}ms, on_med={on_med:.2}ms, delta={delta_med:.2}ms ({overhead_pct:+.2}%), pair_range=[{:.2}%, {:.2}%]",
            min_raw_f64(&pair_deltas_pct),
            max_raw_f64(&pair_deltas_pct),
        );
    }

    let _ = fs::remove_file(&scratch_trace);
    println!("[overhead-2a2] done -> {}", csv_path.display());
}
