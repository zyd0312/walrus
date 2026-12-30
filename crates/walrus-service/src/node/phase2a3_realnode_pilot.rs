// Copyright (c) Walrus Foundation
// SPDX-License-Identifier: Apache-2.0

//! Phase 2A-3 Stage 2C-1 real-node pilot harness (`TestCluster` + HTTP/TLS + RocksDB).
//!
//! Runs paired comparisons across:
//! - `B0`: unmodified Walrus `RecoverySymbolService`
//! - `B1.1c`: lean pre-pool in-flight coalescing + early permit release
//! - `B1.2_ttl500`: fixed-TTL (500 ms) bounded expanded-symbol cache
//!
//! **Important caveat**: On a 4-node or 8-node `TestCluster` with 1,000 logical shards, each
//! physical node hosts 250 or 125 shards respectively. Recovery requests still traverse the real
//! HTTP/TLS stack, `retrieve_multiple_recovery_symbols` (`FuturesOrdered`), RocksDB reads/writes,
//! and per-node Rayon pools, but cross-shard traffic aggregates onto fewer physical processes than
//! a 100-node mainnet deployment. Record this aggregation factor alongside results.
//!
//! All entrypoints are `#[ignore]` so normal unit-test runs on constrained laptops/WSL never
//! execute multi-node `TestCluster` benchmarks.

use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU8, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use futures::future::join_all;
use rand::{RngCore, SeedableRng, rngs::StdRng, seq::SliceRandom};
use walrus_core::{
    BlobId,
    EncodingType,
    Epoch,
    Sliver,
    SliverPairIndex,
    SliverType,
    encoding::{EncodingFactory as _, SliverPair},
    metadata::VerifiedBlobMetadataWithId,
};

use super::{
    recovery_symbol_service::{
        GlobalRuntimeTelemetry,
        RealNodeReuseInit,
        SWITCH_MODE_B0,
        SWITCH_MODE_B1_1C,
        SWITCH_MODE_B1_2_TTL500,
        install_real_node_reuse_init_for_test,
    },
    storage::blob_info::{BlobCertificationStatus, BlobInfo},
};
use crate::test_utils::{StorageNodeHandle, TestCluster};

const MIB: u64 = 1024 * 1024;
const N_SHARDS: usize = 1000;
const BASE_SEED: u64 = 0x2026_1230_2C01;
const DEFAULT_FG_RPS: u64 = 400;
const DEFAULT_FG_SAMPLES: usize = 1_000;
const DEFAULT_FG_TIMEOUT_MS: u64 = 500;
const EXPANDED_TTL_MS: u64 = 500;
const CAP_10M_PER_NODE: u64 = 64 * MIB;
const CAP_128M_PER_NODE: u64 = 384 * MIB;

const CSV_HEADER: &str = "n_nodes,blob_label,d,rep,mode,arm,wall_ms,cpu_core_sec,\
encode_calls,merkle_builds,coalesced_followers,exp_cache_hits,evict_cap,evict_exp,\
rayon_submits,rec_qwait_p50_us,rec_qwait_p99_us,active_workers_avg,active_workers_peak,\
settled_resident_mb,global_resident_peak_mb,global_unsettled_peak_mb,in_flight_expanded_peak_mb,\
mem_avail_mb,vm_rss_mb,open_fds,fg_http_dispatched,fg_http_ok,fg_http_err_rate,\
fg_http_timeout_rate,fg_http_svc_p50_ms,fg_http_svc_p95_ms,fg_http_svc_p99_ms,\
fg_http_e2e_p99_ms,rec_waves_completed,startup_ms\n";

#[derive(Clone, Copy, Debug)]
struct ArmSpec {
    label: &'static str,
    switch_mode: u8,
}

const PILOT_ARMS: [ArmSpec; 3] = [
    ArmSpec {
        label: "B0",
        switch_mode: SWITCH_MODE_B0,
    },
    ArmSpec {
        label: "B1.1c",
        switch_mode: SWITCH_MODE_B1_1C,
    },
    ArmSpec {
        label: "B1.2_ttl500",
        switch_mode: SWITCH_MODE_B1_2_TTL500,
    },
];

struct RealNodeInitGuard;

impl Drop for RealNodeInitGuard {
    fn drop(&mut self) {
        install_real_node_reuse_init_for_test(None);
    }
}

#[derive(Clone, Debug, Default)]
struct FgHttpStats {
    dispatched: usize,
    ok: usize,
    err_rate: f64,
    timeout_rate: f64,
    svc_p50_ms: f64,
    svc_p95_ms: f64,
    svc_p99_ms: f64,
    e2e_p99_ms: f64,
}

#[derive(Clone, Debug, Default)]
struct ClusterReuseSnapshot {
    encode_calls: u64,
    merkle_builds: u64,
    coalesced_followers: u64,
    exp_cache_hits: u64,
    evict_cap: u64,
    evict_exp: u64,
    settled_resident_mb: f64,
    global_resident_peak_mb: f64,
    global_unsettled_peak_mb: f64,
    in_flight_expanded_peak_mb: f64,
    rayon_submits: u64,
    rec_qwait_p50_us: f64,
    rec_qwait_p99_us: f64,
    active_workers_avg: f64,
    active_workers_peak: u64,
}

#[derive(Clone, Debug)]
struct CsvRow {
    n_nodes: usize,
    blob_label: &'static str,
    d: usize,
    rep: usize,
    mode: &'static str,
    arm: &'static str,
    wall_ms: f64,
    cpu_core_sec: f64,
    snap: ClusterReuseSnapshot,
    fg: FgHttpStats,
    rec_waves_completed: usize,
    startup_ms: f64,
}

fn results_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("PHASE2A3_REALNODE_OUT_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../experiments/phase2a3/realnode_pilot/results")
}

fn env_u64(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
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

fn vm_hwm_mb() -> f64 {
    read_proc_mb("/proc/self/status", "VmHWM:")
}

fn open_fds() -> usize {
    fs::read_dir("/proc/self/fd").map(|it| it.count()).unwrap_or(0)
}

fn percentile_f64(samples: &[f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = ((sorted.len() as f64 * p).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[idx]
}

fn open_csv(path: &Path) -> BufWriter<File> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create results dir");
    }
    let mut writer = BufWriter::new(File::create(path).expect("create csv"));
    writer
        .write_all(CSV_HEADER.as_bytes())
        .expect("write csv header");
    writer
}

fn write_csv_row(w: &mut BufWriter<File>, row: &CsvRow) {
    writeln!(
        w,
        "{},{},{},{},{},{},{:.3},{:.6},{},{},{},{},{},{},{},{:.2},{:.2},{:.3},{},{:.3},{:.3},{:.3},{:.3},{:.1},{:.1},{},{},{},{:.6},{:.6},{:.3},{:.3},{:.3},{:.3},{},{:.2}",
        row.n_nodes,
        row.blob_label,
        row.d,
        row.rep,
        row.mode,
        row.arm,
        row.wall_ms,
        row.cpu_core_sec,
        row.snap.encode_calls,
        row.snap.merkle_builds,
        row.snap.coalesced_followers,
        row.snap.exp_cache_hits,
        row.snap.evict_cap,
        row.snap.evict_exp,
        row.snap.rayon_submits,
        row.snap.rec_qwait_p50_us,
        row.snap.rec_qwait_p99_us,
        row.snap.active_workers_avg,
        row.snap.active_workers_peak,
        row.snap.settled_resident_mb,
        row.snap.global_resident_peak_mb,
        row.snap.global_unsettled_peak_mb,
        row.snap.in_flight_expanded_peak_mb,
        mem_available_mb(),
        vm_rss_mb(),
        open_fds(),
        row.fg.dispatched,
        row.fg.ok,
        row.fg.err_rate,
        row.fg.timeout_rate,
        row.fg.svc_p50_ms,
        row.fg.svc_p95_ms,
        row.fg.svc_p99_ms,
        row.fg.e2e_p99_ms,
        row.rec_waves_completed,
        row.startup_ms,
    )
    .expect("write csv row");
    w.flush().expect("flush csv");
}

async fn build_pilot_cluster(
    n_nodes: usize,
    expanded_max_bytes: u64,
    expanded_ttl_ms: u64,
) -> (
    TestCluster<StorageNodeHandle>,
    Arc<AtomicU8>,
    Arc<GlobalRuntimeTelemetry>,
    f64,
) {
    assert_eq!(N_SHARDS % n_nodes, 0, "n_nodes must evenly divide 1000");
    let shards_per_node = N_SHARDS / n_nodes;
    let mut assignments: Vec<Vec<u16>> = Vec::with_capacity(n_nodes);
    for i in 0..n_nodes {
        let start = (i * shards_per_node) as u16;
        let end = ((i + 1) * shards_per_node) as u16;
        assignments.push((start..end).collect());
    }
    let refs: Vec<&[u16]> = assignments.iter().map(|v| v.as_slice()).collect();

    let active_mode = Arc::new(AtomicU8::new(SWITCH_MODE_B0));
    let global_telemetry = Arc::new(GlobalRuntimeTelemetry::default());
    let init_guard = RealNodeInitGuard;
    install_real_node_reuse_init_for_test(Some(RealNodeReuseInit {
        active_mode: Arc::clone(&active_mode),
        expanded_max_bytes,
        expanded_ttl_ms,
        global_telemetry: Arc::clone(&global_telemetry),
    }));

    let t0 = Instant::now();
    let cluster: TestCluster<StorageNodeHandle> = TestCluster::<StorageNodeHandle>::builder()
        .with_shard_assignment(&refs)
        .build()
        .await
        .expect("build real-node TestCluster");
    drop(init_guard);

    for node in &cluster.nodes {
        let inner = &node.storage_node.inner;
        let _ = inner
            .latest_event_epoch_sender
            .send(Some(inner.current_committee_epoch()));
        node.storage_node
            .shard_sync_handler
            .wait_until_no_sync_in_progress()
            .await;
    }
    let startup_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[realnode_pilot] cluster built: n_nodes={n_nodes} shards_per_node={shards_per_node} \
         startup_ms={startup_ms:.1} fds={} mem_avail_mb={:.1} vm_rss_mb={:.1} vm_hwm_mb={:.1}",
        open_fds(),
        mem_available_mb(),
        vm_rss_mb(),
        vm_hwm_mb()
    );
    (cluster, active_mode, global_telemetry, startup_ms)
}

async fn seed_certified_blob(
    cluster: &TestCluster<StorageNodeHandle>,
    data: Vec<u8>,
    certified_epoch: Epoch,
) -> (BlobId, Arc<VerifiedBlobMetadataWithId>, Vec<SliverPair>) {
    let enc_cfg = cluster.encoding_config();
    let cfg = enc_cfg.get_for_type(EncodingType::RS2);
    let (pairs, meta) = cfg.encode_with_metadata(data).expect("encode blob");
    let blob_id = *meta.blob_id();
    let meta = Arc::new(meta);
    let blob_info = BlobInfo::new_for_testing(
        100,
        BlobCertificationStatus::Certified,
        walrus_sui::test_utils::event_id_for_testing(),
        Some(certified_epoch),
        Some(certified_epoch),
        None,
    );

    for node_handle in &cluster.nodes {
        let node = &node_handle.storage_node.inner;
        node.storage
            .insert_certified_blob_info_for_test(&blob_id, &blob_info)
            .expect("insert blob info");
        node.storage
            .put_verified_metadata(&meta)
            .await
            .expect("put metadata");
        for shard_idx in node.owned_shards_at_latest_epoch() {
            let pair_idx = shard_idx.to_pair_index(enc_cfg.n_shards(), &blob_id);
            let ss = node
                .storage
                .shard_storage(shard_idx)
                .await
                .expect("shard storage");
            ss.put_sliver(
                blob_id,
                Sliver::Primary(pairs[pair_idx.0 as usize].primary.clone()),
            )
            .await
            .expect("put primary sliver");
            ss.put_sliver(
                blob_id,
                Sliver::Secondary(pairs[pair_idx.0 as usize].secondary.clone()),
            )
            .await
            .expect("put secondary sliver");
        }
    }

    (blob_id, meta, pairs)
}

fn prepare_arm(
    cluster: &TestCluster<StorageNodeHandle>,
    active_mode: &AtomicU8,
    global_telemetry: &GlobalRuntimeTelemetry,
    switch_mode: u8,
) {
    active_mode.store(switch_mode, Ordering::Relaxed);
    for node_handle in &cluster.nodes {
        node_handle
            .storage_node
            .inner
            .symbol_service()
            .clear_all_caches_and_reset_stats_for_test();
    }
    global_telemetry.reset();
}

fn snapshot_cluster_stats(
    cluster: &TestCluster<StorageNodeHandle>,
    global_telemetry: &GlobalRuntimeTelemetry,
) -> ClusterReuseSnapshot {
    let mut snap = ClusterReuseSnapshot::default();
    let mut settled_bytes = 0u64;
    for node_handle in &cluster.nodes {
        let svc = node_handle.storage_node.inner.symbol_service();
        settled_bytes = settled_bytes.saturating_add(svc.settled_expanded_cache_bytes());
        let st = svc.compute_reuse_stats();
        snap.encode_calls += st.encode_calls.load(Ordering::Relaxed);
        snap.merkle_builds += st.merkle_build_calls.load(Ordering::Relaxed);
        snap.coalesced_followers += st.coalesced_followers.load(Ordering::Relaxed);
        snap.exp_cache_hits += st.expanded_cache_hits.load(Ordering::Relaxed);
        snap.evict_cap += st.expanded_cache_evictions_capacity.load(Ordering::Relaxed);
        snap.evict_exp += st.expanded_cache_evictions_expired.load(Ordering::Relaxed);
    }
    let to_mb = |b: u64| b as f64 / MIB as f64;
    let (p50, p99) = global_telemetry.queue_wait_percentiles_for_origin_us("recovery");
    snap.settled_resident_mb = to_mb(settled_bytes);
    snap.global_resident_peak_mb =
        to_mb(global_telemetry.cache_resident_peak_bytes.load(Ordering::Relaxed));
    snap.global_unsettled_peak_mb =
        to_mb(global_telemetry.cache_unsettled_peak_bytes.load(Ordering::Relaxed));
    snap.in_flight_expanded_peak_mb =
        to_mb(global_telemetry.in_flight_expanded_peak_bytes.load(Ordering::Relaxed));
    snap.rayon_submits = global_telemetry.rayon_submits.load(Ordering::Relaxed);
    snap.rec_qwait_p50_us = p50;
    snap.rec_qwait_p99_us = p99;
    snap.active_workers_avg = global_telemetry.active_workers_avg();
    snap.active_workers_peak = global_telemetry.active_workers_peak.load(Ordering::Relaxed);
    snap
}

fn select_scattered_missing_shards(
    node0_shards: &[walrus_core::ShardIndex],
    d: usize,
    seed: u64,
) -> Vec<walrus_core::ShardIndex> {
    let mut pool = node0_shards.to_vec();
    let mut rng = StdRng::seed_from_u64(seed);
    pool.shuffle(&mut rng);
    pool.into_iter().take(d).collect()
}

/// Deletes `missing_shards` on `node0`, runs concurrent real `committee_service.recover_sliver`
/// for all `2 * d` slivers, persists them into RocksDB, and verifies byte-exact readback.
async fn run_one_recovery_wave(
    cluster: &TestCluster<StorageNodeHandle>,
    blob_id: &BlobId,
    meta: &Arc<VerifiedBlobMetadataWithId>,
    pairs: &[SliverPair],
    missing_shards: &[walrus_core::ShardIndex],
    certified_epoch: Epoch,
) {
    let enc_cfg = cluster.encoding_config();
    let node0 = &cluster.nodes[0].storage_node.inner;

    for &sid in missing_shards {
        let ss = node0.storage.shard_storage(sid).await.expect("ss");
        ss.delete_sliver_pair_for_test(blob_id).expect("del pair");
    }

    let mut futs = Vec::with_capacity(missing_shards.len() * 2);
    for &sid in missing_shards {
        let pair_idx = sid.to_pair_index(enc_cfg.n_shards(), blob_id);
        for sliver_type in [SliverType::Primary, SliverType::Secondary] {
            let cs = Arc::clone(&node0.committee_service);
            let m = Arc::clone(meta);
            futs.push(async move {
                let sliver = cs
                    .recover_sliver(m, pair_idx, sliver_type, certified_epoch)
                    .await
                    .expect("recover_sliver must succeed");
                (sid, pair_idx, sliver_type, sliver)
            });
        }
    }

    let recovered = join_all(futs).await;
    for (sid, pair_idx, sliver_type, sliver) in recovered {
        let expected = match sliver_type {
            SliverType::Primary => Sliver::Primary(pairs[pair_idx.0 as usize].primary.clone()),
            SliverType::Secondary => {
                Sliver::Secondary(pairs[pair_idx.0 as usize].secondary.clone())
            }
        };
        assert_eq!(sliver, expected, "recovered sliver mismatch");
        let ss = node0.storage.shard_storage(sid).await.expect("ss");
        ss.put_sliver(*blob_id, sliver)
            .await
            .expect("persist recovered sliver");
        let readback = ss
            .get_sliver(blob_id, sliver_type)
            .expect("db get")
            .expect("persisted sliver must exist");
        assert_eq!(readback, expected, "RocksDB readback mismatch");
    }
}

/// Builds a deterministic open-loop HTTP/TLS read schedule targeting helper nodes `1..n_nodes`.
fn build_fg_schedule(
    cluster: &TestCluster<StorageNodeHandle>,
    fg_blob_id: &BlobId,
    n_samples: usize,
    seed: u64,
) -> Vec<(usize, SliverPairIndex, SliverType)> {
    let enc_cfg = cluster.encoding_config();
    let mut targets = Vec::new();
    for node_idx in 1..cluster.nodes.len() {
        for sid in cluster.nodes[node_idx]
            .storage_node
            .inner
            .owned_shards_at_latest_epoch()
        {
            let pair_idx = sid.to_pair_index(enc_cfg.n_shards(), fg_blob_id);
            targets.push((node_idx, pair_idx, SliverType::Primary));
        }
    }
    if targets.is_empty() {
        for sid in cluster.nodes[0]
            .storage_node
            .inner
            .owned_shards_at_latest_epoch()
        {
            let pair_idx = sid.to_pair_index(enc_cfg.n_shards(), fg_blob_id);
            targets.push((0usize, pair_idx, SliverType::Primary));
        }
    }
    let mut rng = StdRng::seed_from_u64(seed);
    targets.shuffle(&mut rng);
    (0..n_samples)
        .map(|i| targets[i % targets.len()])
        .collect()
}

/// Runs an open-loop HTTP/TLS `get_sliver_by_type` workload at `fg_rps` for `schedule.len()`
/// requests, never waiting for prior responses before firing the next interval tick.
async fn run_open_loop_fg_http(
    cluster: &TestCluster<StorageNodeHandle>,
    fg_blob_id: BlobId,
    schedule: &[(usize, SliverPairIndex, SliverType)],
    fg_rps: u64,
    timeout_dur: Duration,
) -> FgHttpStats {
    let interval_dur = Duration::from_secs_f64(1.0 / fg_rps.max(1) as f64);
    let mut ticker = tokio::time::interval(interval_dur);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Burst);

    let start = Instant::now();
    let mut handles = Vec::with_capacity(schedule.len());
    for (idx, &(node_idx, pair_idx, sliver_type)) in schedule.iter().enumerate() {
        ticker.tick().await;
        let scheduled_at = start + interval_dur * idx as u32;
        let client = cluster.client(node_idx).clone();
        handles.push(tokio::spawn(async move {
            let dispatch_at = Instant::now();
            let sched_delay_ms = dispatch_at
                .saturating_duration_since(scheduled_at)
                .as_secs_f64()
                * 1000.0;
            let req_start = Instant::now();
            let res = tokio::time::timeout(
                timeout_dur,
                client.get_sliver_by_type(&fg_blob_id, pair_idx, sliver_type),
            )
            .await;
            let svc_ms = req_start.elapsed().as_secs_f64() * 1000.0;
            let e2e_ms = sched_delay_ms + svc_ms;
            match res {
                Ok(Ok(_sliver)) => (true, false, svc_ms, e2e_ms),
                Ok(Err(_err)) => (false, false, svc_ms, e2e_ms),
                Err(_elapsed) => (false, true, svc_ms, e2e_ms),
            }
        }));
    }

    let mut svc_ok = Vec::with_capacity(schedule.len());
    let mut e2e_ok = Vec::with_capacity(schedule.len());
    let mut ok = 0usize;
    let mut errs = 0usize;
    let mut timeouts = 0usize;
    for h in handles {
        match h.await {
            Ok((true, _, svc_ms, e2e_ms)) => {
                ok += 1;
                svc_ok.push(svc_ms);
                e2e_ok.push(e2e_ms);
            }
            Ok((false, true, _, _)) => {
                errs += 1;
                timeouts += 1;
            }
            Ok((false, false, _, _)) | Err(_) => {
                errs += 1;
            }
        }
    }
    let total = schedule.len().max(1) as f64;
    FgHttpStats {
        dispatched: schedule.len(),
        ok,
        err_rate: errs as f64 / total,
        timeout_rate: timeouts as f64 / total,
        svc_p50_ms: percentile_f64(&svc_ok, 0.50),
        svc_p95_ms: percentile_f64(&svc_ok, 0.95),
        svc_p99_ms: percentile_f64(&svc_ok, 0.99),
        e2e_p99_ms: percentile_f64(&e2e_ok, 0.99),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_idle_matrix(
    writer: &mut BufWriter<File>,
    cluster: &TestCluster<StorageNodeHandle>,
    active_mode: &AtomicU8,
    global_telemetry: &GlobalRuntimeTelemetry,
    n_nodes: usize,
    blob_label: &'static str,
    blob_id: &BlobId,
    meta: &Arc<VerifiedBlobMetadataWithId>,
    pairs: &[SliverPair],
    certified_epoch: Epoch,
    startup_ms: f64,
    ds: &[usize],
    reps: usize,
) {
    let node0_shards = cluster.nodes[0]
        .storage_node
        .inner
        .owned_shards_at_latest_epoch();
    for &d in ds {
        for rep in 0..reps {
            let missing =
                select_scattered_missing_shards(&node0_shards, d, BASE_SEED ^ (d as u64) << 16 ^ rep as u64);
            // Rotate arm order across paired rounds to cancel cache/OS drift.
            for k in 0..PILOT_ARMS.len() {
                let arm = PILOT_ARMS[(rep + k) % PILOT_ARMS.len()];
                prepare_arm(cluster, active_mode, global_telemetry, arm.switch_mode);
                let cpu0 = cpu_core_sec();
                let t0 = Instant::now();
                run_one_recovery_wave(cluster, blob_id, meta, pairs, &missing, certified_epoch)
                    .await;
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let cpu_sec = (cpu_core_sec() - cpu0).max(0.0);
                let snap = snapshot_cluster_stats(cluster, global_telemetry);
                write_csv_row(
                    writer,
                    &CsvRow {
                        n_nodes,
                        blob_label,
                        d,
                        rep,
                        mode: "idle_recover_persist",
                        arm: arm.label,
                        wall_ms,
                        cpu_core_sec: cpu_sec,
                        snap,
                        fg: FgHttpStats::default(),
                        rec_waves_completed: 1,
                        startup_ms,
                    },
                );
            }
        }
        println!("[realnode_pilot] idle done: n_nodes={n_nodes} blob={blob_label} d={d} reps={reps}");
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_fg_matrix(
    writer: &mut BufWriter<File>,
    cluster: &TestCluster<StorageNodeHandle>,
    active_mode: &AtomicU8,
    global_telemetry: &GlobalRuntimeTelemetry,
    n_nodes: usize,
    blob_label: &'static str,
    rec_blob_id: &BlobId,
    rec_meta: &Arc<VerifiedBlobMetadataWithId>,
    rec_pairs: &[SliverPair],
    fg_blob_id: BlobId,
    certified_epoch: Epoch,
    startup_ms: f64,
    ds: &[usize],
    reps: usize,
    baseline_reps: usize,
) {
    let fg_rps = env_u64("PHASE2A3_FG_RPS", DEFAULT_FG_RPS);
    let fg_samples = env_u64("PHASE2A3_FG_SAMPLES", DEFAULT_FG_SAMPLES as u64) as usize;
    let fg_timeout = Duration::from_millis(env_u64("PHASE2A3_FG_TIMEOUT_MS", DEFAULT_FG_TIMEOUT_MS));
    let schedule = build_fg_schedule(cluster, &fg_blob_id, fg_samples, BASE_SEED ^ 0xF600);
    let node0_shards = cluster.nodes[0]
        .storage_node
        .inner
        .owned_shards_at_latest_epoch();

    // 1. No-recovery HTTP/TLS foreground baseline.
    for rep in 0..baseline_reps {
        prepare_arm(cluster, active_mode, global_telemetry, SWITCH_MODE_B0);
        let cpu0 = cpu_core_sec();
        let t0 = Instant::now();
        let fg = run_open_loop_fg_http(cluster, fg_blob_id, &schedule, fg_rps, fg_timeout).await;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let cpu_sec = (cpu_core_sec() - cpu0).max(0.0);
        let snap = snapshot_cluster_stats(cluster, global_telemetry);
        write_csv_row(
            writer,
            &CsvRow {
                n_nodes,
                blob_label,
                d: 0,
                rep,
                mode: "fg_http_baseline_no_recovery",
                arm: "B0",
                wall_ms,
                cpu_core_sec: cpu_sec,
                snap,
                fg,
                rec_waves_completed: 0,
                startup_ms,
            },
        );
    }

    // 2. Concurrent recovery + open-loop HTTP/TLS foreground reads.
    for &d in ds {
        for rep in 0..reps {
            let missing = select_scattered_missing_shards(
                &node0_shards,
                d,
                BASE_SEED ^ 0xCAFE_0000 ^ ((d as u64) << 16) ^ rep as u64,
            );
            for k in 0..PILOT_ARMS.len() {
                let arm = PILOT_ARMS[(rep + k) % PILOT_ARMS.len()];
                prepare_arm(cluster, active_mode, global_telemetry, arm.switch_mode);
                let stop_flag = Arc::new(AtomicU8::new(0));
                let waves = Arc::new(AtomicUsize::new(0));

                let cpu0 = cpu_core_sec();
                let t0 = Instant::now();

                let rec_task = {
                    let stop = Arc::clone(&stop_flag);
                    let wcount = Arc::clone(&waves);
                    let cluster_ref = cluster;
                    let m = Arc::clone(rec_meta);
                    let bid = *rec_blob_id;
                    let miss = missing.clone();
                    async move {
                        while stop.load(Ordering::Relaxed) == 0 {
                            run_one_recovery_wave(
                                cluster_ref,
                                &bid,
                                &m,
                                rec_pairs,
                                &miss,
                                certified_epoch,
                            )
                            .await;
                            wcount.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                };
                let fg_task = async {
                    let stats =
                        run_open_loop_fg_http(cluster, fg_blob_id, &schedule, fg_rps, fg_timeout)
                            .await;
                    stop_flag.store(1, Ordering::Relaxed);
                    stats
                };
                let (_, fg) = tokio::join!(rec_task, fg_task);
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let cpu_sec = (cpu_core_sec() - cpu0).max(0.0);
                let snap = snapshot_cluster_stats(cluster, global_telemetry);
                write_csv_row(
                    writer,
                    &CsvRow {
                        n_nodes,
                        blob_label,
                        d,
                        rep,
                        mode: "regime_c_http_fg",
                        arm: arm.label,
                        wall_ms,
                        cpu_core_sec: cpu_sec,
                        snap,
                        fg,
                        rec_waves_completed: waves.load(Ordering::Relaxed),
                        startup_ms,
                    },
                );
            }
        }
        println!("[realnode_pilot] fg done: n_nodes={n_nodes} blob={blob_label} d={d} reps={reps}");
    }
}

/// Smoke check (dedicated server): 4 nodes × 250 shards = 1000, 10 MiB blob,
/// `d ∈ {1, 7}` × 3 paired rounds idle + `d=7` × 3 paired rounds HTTP/TLS FG + 2 baselines.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn run_phase2a3_realnode_smoke() {
    let out_dir = results_dir();
    let (cluster, active_mode, global_telemetry, startup_ms) =
        build_pilot_cluster(4, CAP_10M_PER_NODE, EXPANDED_TTL_MS).await;
    let certified_epoch = cluster.nodes[0].storage_node.inner.current_committee_epoch();

    let (rec_bid, rec_meta, rec_pairs) = seed_certified_blob(
        &cluster,
        deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ 0x10),
        certified_epoch,
    )
    .await;
    let (fg_bid, _fg_meta, _fg_pairs) = seed_certified_blob(
        &cluster,
        deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ 0xF0),
        certified_epoch,
    )
    .await;

    let mut writer = open_csv(&out_dir.join("smoke_4nodes_10mib.csv"));
    run_idle_matrix(
        &mut writer,
        &cluster,
        &active_mode,
        &global_telemetry,
        4,
        "10MiB",
        &rec_bid,
        &rec_meta,
        &rec_pairs,
        certified_epoch,
        startup_ms,
        &[1, 7],
        3,
    )
    .await;
    run_fg_matrix(
        &mut writer,
        &cluster,
        &active_mode,
        &global_telemetry,
        4,
        "10MiB",
        &rec_bid,
        &rec_meta,
        &rec_pairs,
        fg_bid,
        certified_epoch,
        startup_ms,
        &[7],
        3,
        2,
    )
    .await;
    println!("[realnode_pilot] smoke complete: {}", out_dir.display());
}

/// Full 10 MiB pilot (dedicated server):
/// - 4n × 250 shards: `d ∈ {1, 7, 22}` × 10 paired rounds idle + `d ∈ {7, 22}` × 10 rounds FG
/// - 8n × 125 shards: `d ∈ {1, 7}` × 5 paired rounds idle + 5 rounds FG
#[tokio::test(flavor = "multi_thread", worker_threads = 16)]
#[ignore]
async fn run_phase2a3_realnode_10mib() {
    let out_dir = results_dir();

    // 4-node 10 MiB
    {
        let (cluster, active_mode, global_telemetry, startup_ms) =
            build_pilot_cluster(4, CAP_10M_PER_NODE, EXPANDED_TTL_MS).await;
        let certified_epoch = cluster.nodes[0].storage_node.inner.current_committee_epoch();
        let (rec_bid, rec_meta, rec_pairs) = seed_certified_blob(
            &cluster,
            deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ 0x104),
            certified_epoch,
        )
        .await;
        let (fg_bid, _fg_meta, _fg_pairs) = seed_certified_blob(
            &cluster,
            deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ 0xF04),
            certified_epoch,
        )
        .await;

        let mut idle_w = open_csv(&out_dir.join("realnode_4n_10mib_idle.csv"));
        run_idle_matrix(
            &mut idle_w,
            &cluster,
            &active_mode,
            &global_telemetry,
            4,
            "10MiB",
            &rec_bid,
            &rec_meta,
            &rec_pairs,
            certified_epoch,
            startup_ms,
            &[1, 7, 22],
            10,
        )
        .await;

        let mut fg_w = open_csv(&out_dir.join("realnode_4n_10mib_fg.csv"));
        run_fg_matrix(
            &mut fg_w,
            &cluster,
            &active_mode,
            &global_telemetry,
            4,
            "10MiB",
            &rec_bid,
            &rec_meta,
            &rec_pairs,
            fg_bid,
            certified_epoch,
            startup_ms,
            &[7, 22],
            10,
            2,
        )
        .await;
    }

    // 8-node 10 MiB
    {
        let (cluster, active_mode, global_telemetry, startup_ms) =
            build_pilot_cluster(8, CAP_10M_PER_NODE, EXPANDED_TTL_MS).await;
        let certified_epoch = cluster.nodes[0].storage_node.inner.current_committee_epoch();
        let (rec_bid, rec_meta, rec_pairs) = seed_certified_blob(
            &cluster,
            deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ 0x108),
            certified_epoch,
        )
        .await;
        let (fg_bid, _fg_meta, _fg_pairs) = seed_certified_blob(
            &cluster,
            deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ 0xF08),
            certified_epoch,
        )
        .await;

        let mut w8 = open_csv(&out_dir.join("realnode_8n_10mib.csv"));
        run_idle_matrix(
            &mut w8,
            &cluster,
            &active_mode,
            &global_telemetry,
            8,
            "10MiB",
            &rec_bid,
            &rec_meta,
            &rec_pairs,
            certified_epoch,
            startup_ms,
            &[1, 7],
            5,
        )
        .await;
        run_fg_matrix(
            &mut w8,
            &cluster,
            &active_mode,
            &global_telemetry,
            8,
            "10MiB",
            &rec_bid,
            &rec_meta,
            &rec_pairs,
            fg_bid,
            certified_epoch,
            startup_ms,
            &[1, 7],
            5,
            2,
        )
        .await;
    }

    println!("[realnode_pilot] 10MiB pilot complete: {}", out_dir.display());
}

/// Full 128 MiB pilot (dedicated server, recommended >= 64 GiB RAM):
/// - 4n × 250 shards: `d ∈ {1, 7, 22}` × 10 paired rounds idle + `d=7` × 5 rounds HTTP/TLS FG.
#[tokio::test(flavor = "multi_thread", worker_threads = 16)]
#[ignore]
async fn run_phase2a3_realnode_128mib() {
    let out_dir = results_dir();
    let (cluster, active_mode, global_telemetry, startup_ms) =
        build_pilot_cluster(4, CAP_128M_PER_NODE, EXPANDED_TTL_MS).await;
    let certified_epoch = cluster.nodes[0].storage_node.inner.current_committee_epoch();

    let (rec_bid, rec_meta, rec_pairs) = seed_certified_blob(
        &cluster,
        deterministic_bytes((128 * MIB) as usize, BASE_SEED ^ 0x1284),
        certified_epoch,
    )
    .await;
    let (fg_bid, _fg_meta, _fg_pairs) = seed_certified_blob(
        &cluster,
        deterministic_bytes((10 * MIB) as usize, BASE_SEED ^ 0xF128),
        certified_epoch,
    )
    .await;

    let mut idle_w = open_csv(&out_dir.join("realnode_4n_128mib_idle.csv"));
    run_idle_matrix(
        &mut idle_w,
        &cluster,
        &active_mode,
        &global_telemetry,
        4,
        "128MiB",
        &rec_bid,
        &rec_meta,
        &rec_pairs,
        certified_epoch,
        startup_ms,
        &[1, 7, 22],
        10,
    )
    .await;

    let mut fg_w = open_csv(&out_dir.join("realnode_4n_128mib_fg.csv"));
    run_fg_matrix(
        &mut fg_w,
        &cluster,
        &active_mode,
        &global_telemetry,
        4,
        "128MiB",
        &rec_bid,
        &rec_meta,
        &rec_pairs,
        fg_bid,
        certified_epoch,
        startup_ms,
        &[7],
        5,
        2,
    )
    .await;

    println!("[realnode_pilot] 128MiB pilot complete: {}", out_dir.display());
}
