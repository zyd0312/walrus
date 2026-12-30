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
    collections::HashMap,
    fs::{self, File},
    io::{BufWriter, Write},
    num::NonZeroU16,
    path::PathBuf,
    sync::{
        Arc,
        Mutex,
        atomic::{AtomicBool, Ordering},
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
const BASE_SEED: u64 = 0x2026_1230_2A02;
const FG_TIMEOUT_MS: f64 = 200.0;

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
