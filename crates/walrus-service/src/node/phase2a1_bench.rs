// Copyright (c) Walrus Foundation
// SPDX-License-Identifier: Apache-2.0

//! Phase 2A-1 real-component and dual-path recovery measurement harnesses.
//!
//! Run with:
//! ```bash
//! cargo +1.98 test --no-default-features --features test-utils --profile test-opt -j 2 \
//!   -p walrus-service --lib phase2a1_bench -- --ignored --nocapture --test-threads=1
//! ```

use std::{
    collections::HashMap,
    fs::{self, File},
    hint::black_box,
    io::{BufWriter, Write},
    num::NonZeroU16,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use fastcrypto::traits::KeyPair as _;
use futures::future::join_all;
use rand::{RngCore, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::ThreadPoolBuilder as RayonThreadPoolBuilder;
use sui_types::base_types::ObjectID;
use tempfile::TempDir;
use tower::{Service, ServiceExt as _, util::BoxCloneService};
use walrus_core::{
    BlobId,
    EncodingType,
    Epoch,
    NetworkPublicKey,
    PublicKey,
    ShardIndex,
    Sliver,
    SliverIndex,
    SliverPairIndex,
    SliverType,
    encoding::{
        EncodingConfig,
        EncodingFactory as _,
        Primary,
        PrimarySliver,
        RequiredCount,
        Secondary,
        SecondarySliver,
        SliverData,
    },
    keys::{NetworkKeyPair, ProtocolKeyPair},
    metadata::VerifiedBlobMetadataWithId,
};
use walrus_sdk::active_committees::ActiveCommittees;
use walrus_storage_node_client::error::ClientBuildError;
use walrus_sui::types::{Committee, StorageNode as SuiStorageNode};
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
    epoch_change::completion::CompletionSlot,
    node_recovery,
    recovery_symbol_service::{RecoverySymbolRequest, RecoverySymbolService},
    recovery_trace,
    storage::{
        ShardStatus,
        blob_info::{BlobCertificationStatus, BlobInfo},
        sliver_store::{PrimarySliverData, SecondarySliverData},
    },
    thread_pool::{RayonThreadPool, ThreadPoolBuilder},
};
use crate::{
    node::config::ShardSyncConfig,
    test_utils::{StorageNodeHandle, TestCluster},
};

const MIB: u64 = 1024 * 1024;
const OUT_BASE: &str = "/home/zzzz/blockchain/mysten/experiments/phase2a1";

fn deterministic_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut buf = vec![0u8; len];
    rng.fill_bytes(&mut buf);
    buf
}

fn median_us(samples: &[f64]) -> f64 {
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

fn p95_us(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = ((s.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(s.len() - 1);
    s[idx]
}

fn make_rss(n_threads: usize, max_cap: u64, encoding_config: Arc<EncodingConfig>, label: &str) -> RecoverySymbolService {
    let mut builder = ThreadPoolBuilder::default();
    builder.rayon(RayonThreadPool::new(
        RayonThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .expect("rayon pool")
            .into(),
    ));
    builder.max_concurrent(Some(64));
    RecoverySymbolService::new(
        max_cap,
        encoding_config,
        builder.build_bounded(),
        &Registry::default(),
    )
    .with_helper_node_id(label.to_string())
}

/// 1a. RocksDB sliver read tier calibration at n_shards = 1000.
#[test]
#[ignore]
fn bench_rocksdb_read_tiers() {
    let out_dir = PathBuf::from(OUT_BASE).join("results");
    fs::create_dir_all(&out_dir).expect("create results dir");
    let csv_path = out_dir.join("rocksdb_read_tiers.csv");
    let mut w = BufWriter::new(File::create(&csv_path).expect("create csv"));
    writeln!(
        w,
        "n_shards,blob_label,blob_size_bytes,axis,sliver_bytes,bcs_bytes,tier,n_reads,median_us,p95_us,mean_us,notes"
    )
    .expect("header");

    let enc_cfg = EncodingConfig::new(NonZeroU16::new(1000).expect("nonzero"));
    let config = enc_cfg.get_for_type(EncodingType::RS2);
    let reps = 25usize;

    for &(blob_size, blob_label) in &[
        (1 * MIB, "1MiB"),
        (10 * MIB, "10MiB"),
        (64 * MIB, "64MiB"),
        (128 * MIB, "128MiB"),
    ] {
        let sym_size = config.symbol_size_for_blob(blob_size).expect("sym_size");
        let p_len = config
            .sliver_size_for_blob::<Primary>(blob_size)
            .expect("p_len")
            .get() as usize;
        let s_len = config
            .sliver_size_for_blob::<Secondary>(blob_size)
            .expect("s_len")
            .get() as usize;

        let p_sliver = PrimarySliver::new(
            deterministic_bytes(p_len, 0x1111 ^ blob_size),
            sym_size,
            SliverIndex(0),
        );
        let s_sliver = SecondarySliver::new(
            deterministic_bytes(s_len, 0x2222 ^ blob_size),
            sym_size,
            SliverIndex(0),
        );
        let p_bytes = bcs::to_bytes(&PrimarySliverData::from(p_sliver)).expect("bcs p");
        let s_bytes = bcs::to_bytes(&SecondarySliverData::from(s_sliver)).expect("bcs s");

        let dir = TempDir::new().expect("tempdir");
        let key_p = b"p_sliver_0";
        let key_s = b"s_sliver_0";

        // Write and compact into SST files so reads hit SST (required for O_DIRECT).
        {
            let mut opts = rocksdb::Options::default();
            opts.create_if_missing(true);
            let db = rocksdb::DB::open(&opts, dir.path()).expect("open write db");
            db.put(key_p, &p_bytes).expect("put p");
            db.put(key_s, &s_bytes).expect("put s");
            db.flush().expect("flush");
            db.compact_range::<&[u8], &[u8]>(None, None);
        }

        for &(tier, use_block_cache, use_direct_reads) in &[
            ("rocksdb_block_cache_warm", true, false),
            ("os_page_cache_warm", false, false),
            ("direct_io_cold", false, true),
        ] {
            let mut opts = rocksdb::Options::default();
            opts.create_if_missing(false);
            let mut block_opts = rocksdb::BlockBasedOptions::default();
            if use_block_cache {
                let cache = rocksdb::Cache::new_lru_cache(256 << 20);
                block_opts.set_block_cache(&cache);
            } else {
                block_opts.disable_cache();
            }
            opts.set_block_based_table_factory(&block_opts);
            if use_direct_reads {
                opts.set_use_direct_reads(true);
            }

            let open_res = rocksdb::DB::open_for_read_only(&opts, dir.path(), false);
            let db = match open_res {
                Ok(db) => db,
                Err(err) => {
                    for (axis, slv_len, bcs_len) in
                        [("primary", p_len, p_bytes.len()), ("secondary", s_len, s_bytes.len())]
                    {
                        writeln!(
                            w,
                            "1000,{blob_label},{blob_size},{axis},{slv_len},{bcs_len},{tier},0,0,0,0,open_failed:{err}"
                        )
                        .expect("write err row");
                    }
                    continue;
                }
            };

            let mut read_opts = rocksdb::ReadOptions::default();
            if !use_block_cache {
                read_opts.fill_cache(false);
            }

            for (axis, key, slv_len, bcs_len) in [
                ("primary", key_p.as_slice(), p_len, p_bytes.len()),
                ("secondary", key_s.as_slice(), s_len, s_bytes.len()),
            ] {
                if use_block_cache {
                    for _ in 0..3 {
                        let v = db.get_opt(key, &read_opts).expect("warmup get");
                        black_box(v);
                    }
                }
                let mut samples = Vec::with_capacity(reps);
                let mut ok_reads = 0usize;
                let mut note = String::from(if use_direct_reads {
                    "O_DIRECT_on_ext4_wsl2_host_cache_caveat"
                } else {
                    "ok"
                });
                for _ in 0..reps {
                    let t0 = Instant::now();
                    match db.get_opt(key, &read_opts) {
                        Ok(Some(v)) => {
                            let us = t0.elapsed().as_secs_f64() * 1e6;
                            assert_eq!(v.len(), bcs_len);
                            black_box(v);
                            samples.push(us);
                            ok_reads += 1;
                        }
                        Ok(None) => {
                            note = "missing_key".to_string();
                        }
                        Err(e) => {
                            note = format!("read_err:{e}");
                            break;
                        }
                    }
                }
                let mean = if samples.is_empty() {
                    0.0
                } else {
                    samples.iter().sum::<f64>() / samples.len() as f64
                };
                writeln!(
                    w,
                    "1000,{blob_label},{blob_size},{axis},{slv_len},{bcs_len},{tier},{ok_reads},{:.2},{:.2},{mean:.2},{note}",
                    median_us(&samples),
                    p95_us(&samples)
                )
                .expect("write row");
            }
        }
        w.flush().expect("flush csv");
    }
    println!("[phase2a1] wrote {}", csv_path.display());
}

/// 1b. Real RecoverySymbolService on BoundedThreadPool at n_shards = 1000.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn bench_component_rss_n1000() {
    let trace_path = PathBuf::from(OUT_BASE)
        .join("traces")
        .join("component_rss_n1000.jsonl");
    recovery_trace::enable_trace_file(&trace_path).expect("enable trace");

    let n_shards = 1000u16;
    let enc_cfg = Arc::new(EncodingConfig::new(NonZeroU16::new(n_shards).expect("nz")));
    let config = enc_cfg.get_for_type(EncodingType::RS2);
    let mut rng = StdRng::seed_from_u64(0x2A1B_0001);

    for &(blob_size, blob_label) in &[
        (1 * MIB, "1MiB"),
        (10 * MIB, "10MiB"),
        (64 * MIB, "64MiB"),
        (128 * MIB, "128MiB"),
    ] {
        let sym_size = config.symbol_size_for_blob(blob_size).expect("sym_size");
        let p_len = config
            .sliver_size_for_blob::<Primary>(blob_size)
            .expect("p_len")
            .get() as usize;
        let s_len = config
            .sliver_size_for_blob::<Secondary>(blob_size)
            .expect("s_len")
            .get() as usize;
        let p_src_len = p_len / (sym_size.get() as usize);
        let s_src_len = s_len / (sym_size.get() as usize);

        let p_sliver = Arc::new(Sliver::Primary(SliverData::<Primary>::new(
            deterministic_bytes(p_len, 0x3333 ^ blob_size),
            sym_size,
            SliverIndex(0),
        )));
        let s_sliver = Arc::new(Sliver::Secondary(SliverData::<Secondary>::new(
            deterministic_bytes(s_len, 0x4444 ^ blob_size),
            sym_size,
            SliverIndex(0),
        )));
        let blob_id = BlobId([blob_label.as_bytes()[0]; 32]);

        for &cache_state in &["cold", "warm"] {
            for &k in &[1usize, 4, 7, 32] {
                for &(axis_label, ref sliver, src_len, is_primary_source) in &[
                    ("primary_src", Arc::clone(&p_sliver), p_src_len, true),
                    ("secondary_src", Arc::clone(&s_sliver), s_src_len, false),
                ] {
                    let rss = make_rss(
                        8,
                        64,
                        enc_cfg.clone(),
                        &format!("{blob_label}_{axis_label}_k{k}_{cache_state}"),
                    );

                    // Pick k distinct target sliver indices mixed across source & derived
                    let mut all_targets: Vec<usize> = (0..n_shards as usize).collect();
                    all_targets.shuffle(&mut rng);
                    let targets = &all_targets[..k];

                    if cache_state == "warm" {
                        let warm_idx = SliverIndex(0);
                        let warm_pair = if is_primary_source {
                            warm_idx.to_pair_index::<Secondary>(NonZeroU16::new(n_shards).expect("nz"))
                        } else {
                            warm_idx.to_pair_index::<Primary>(NonZeroU16::new(n_shards).expect("nz"))
                        };
                        let mut s = rss.clone();
                        let _ = s
                            .ready()
                            .await
                            .expect("ready")
                            .call(RecoverySymbolRequest {
                                blob_id,
                                source_sliver: Arc::clone(&sliver),
                                encoding_type: EncodingType::RS2,
                                target_pair_index: warm_pair,
                            })
                            .await
                            .expect("warm call");
                    }

                    // Run 3 rounds per configuration
                    for _round in 0..3 {
                        let mut futs = Vec::with_capacity(k);
                        for &ti in targets {
                            let target_idx = SliverIndex(ti as u16);
                            let target_pair = if is_primary_source {
                                target_idx.to_pair_index::<Secondary>(NonZeroU16::new(n_shards).expect("nz"))
                            } else {
                                target_idx.to_pair_index::<Primary>(NonZeroU16::new(n_shards).expect("nz"))
                            };
                            let mut svc = rss.clone();
                            let slv = Arc::clone(&sliver);
                            let _ = src_len;
                            futs.push(async move {
                                svc.ready()
                                    .await
                                    .expect("ready")
                                    .call(RecoverySymbolRequest {
                                        blob_id,
                                        source_sliver: slv,
                                        encoding_type: EncodingType::RS2,
                                        target_pair_index: target_pair,
                                    })
                                    .await
                                    .expect("serve symbol")
                            });
                        }
                        let _ = join_all(futs).await;
                    }
                }
            }
        }
    }

    recovery_trace::flush_and_disable();
    println!("[phase2a1] wrote {}", trace_path.display());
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
struct InProcServiceFactory {
    services: HashMap<PublicKey, BoxCloneService<Request, Response, NodeServiceError>>,
}

#[async_trait::async_trait]
impl NodeServiceFactory for InProcServiceFactory {
    type Service = BoxCloneService<Request, Response, NodeServiceError>;

    async fn make_service(
        &mut self,
        info: &SuiStorageNode,
        _encoding_config: &Arc<EncodingConfig>,
    ) -> Result<Self::Service, ClientBuildError> {
        Ok(self
            .services
            .get(&info.public_key)
            .expect("node service present")
            .clone())
    }

    fn connect_timeout(&mut self, _timeout: Duration) {}
}

fn build_committee_1000_shards(
    seed: u64,
    n_nodes: usize,
) -> (Committee, HashMap<ShardIndex, PublicKey>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let n_shards = 1000usize;
    let per_node = n_shards / n_nodes;
    let mut members = Vec::with_capacity(n_nodes);
    let mut shard_to_pk = HashMap::new();
    for i in 0..n_nodes {
        let kp = ProtocolKeyPair::generate_with_rng(&mut rng);
        let nkp = NetworkKeyPair::generate_with_rng(&mut rng);
        let pk = kp.public().clone();
        let npk: NetworkPublicKey = nkp.public().clone();
        let start = (i * per_node) as u16;
        let end = if i + 1 == n_nodes {
            n_shards as u16
        } else {
            ((i + 1) * per_node) as u16
        };
        let shard_ids: Vec<ShardIndex> = (start..end).map(ShardIndex).collect();
        for &sid in &shard_ids {
            shard_to_pk.insert(sid, pk.clone());
        }
        members.push(SuiStorageNode {
            name: format!("node-{i}"),
            node_id: ObjectID::random_from_rng(&mut rng),
            network_address: walrus_sui::types::NetworkAddress(format!("127.0.0.1:{}", 10000 + i)),
            public_key: pk,
            next_epoch_public_key: None,
            network_public_key: npk,
            metadata: ObjectID::random_from_rng(&mut rng),
            shard_ids,
        });
    }
    let committee = Committee::new(members, 1, NonZeroU16::new(n_shards as u16).expect("nz"))
        .expect("committee");
    (committee, shard_to_pk)
}

/// 1c. Real RecoverSliver + SymbolTracker + RemainingShards at n_shards = 1000.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn bench_recover_sliver_n1000() {
    let trace_path = PathBuf::from(OUT_BASE)
        .join("traces")
        .join("recover_sliver_n1000.jsonl");
    recovery_trace::enable_trace_file(&trace_path).expect("enable trace");

    let n_shards = 1000u16;
    let enc_cfg = Arc::new(EncodingConfig::new(NonZeroU16::new(n_shards).expect("nz")));
    let config = enc_cfg.get_for_type(EncodingType::RS2);
    let (committee, _) = build_committee_1000_shards(0x2A1C, 100);
    let prev_committee = Committee::new(
        committee.members().to_vec(),
        0,
        committee.n_shards(),
    )
    .expect("prev committee");
    let active = Arc::new(ActiveCommittees::new(committee.clone(), Some(prev_committee)));

    for &(blob_size, blob_label) in &[(1 * MIB, "1MiB"), (10 * MIB, "10MiB")] {
        let data = deterministic_bytes(blob_size as usize, 0x5555 ^ blob_size);
        let (pairs, metadata) = config.encode_with_metadata(data).expect("encode blob");
        let pairs = Arc::new(pairs);
        let metadata = Arc::new(metadata);
        let blob_id = *metadata.blob_id();
        let rss = make_rss(8, 2000, enc_cfg.clone(), &format!("inproc_{blob_label}"));

        let mut services = HashMap::new();
        for member in committee.members() {
            let pairs = Arc::clone(&pairs);
            let rss = rss.clone();
            let shard_ids = member.shard_ids.clone();
            let enc_cfg = Arc::clone(&enc_cfg);
            let svc = tower::util::service_fn(move |req: Request| {
                let pairs = Arc::clone(&pairs);
                let rss = rss.clone();
                let shard_ids = shard_ids.clone();
                let enc_cfg = Arc::clone(&enc_cfg);
                async move {
                    match req {
                        Request::ListVerifiedRecoverySymbols {
                            filter,
                            metadata,
                            target_index,
                            target_type,
                        } => {
                            let target_pair = if target_type == SliverType::Primary {
                                target_index.to_pair_index::<Primary>(enc_cfg.n_shards())
                            } else {
                                target_index.to_pair_index::<Secondary>(enc_cfg.n_shards())
                            };
                            let mut out = Vec::new();
                            let t_ver_start = Instant::now();
                            for &sid in &shard_ids {
                                let pair_idx = sid.to_pair_index(enc_cfg.n_shards(), metadata.blob_id());
                                let source_sliver = if target_type == SliverType::Primary {
                                    Arc::new(Sliver::Secondary(pairs[pair_idx.0 as usize].secondary.clone()))
                                } else {
                                    Arc::new(Sliver::Primary(pairs[pair_idx.0 as usize].primary.clone()))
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
                            let _ = t_ver_start.elapsed();
                            Ok(Response::VerifiedRecoverySymbols(out))
                        }
                        other => panic!("unexpected request: {other:?}"),
                    }
                }
            })
            .boxed_clone();
            services.insert(member.public_key.clone(), svc);
        }

        for &additional in &[0usize, 32, 64] {
            let cs = NodeCommitteeService::builder()
                .randomness(StdRng::seed_from_u64(0x9000 ^ additional as u64 ^ blob_size))
                .config(CommitteeServiceConfig {
                    experimental_sliver_recovery_additional_symbols: additional,
                    sliver_request_timeout: Duration::from_secs(30),
                    ..Default::default()
                })
                .build_with_factory(
                    StaticLookupService(Arc::clone(&active)),
                    InProcServiceFactory {
                        services: services.clone(),
                    },
                )
                .await
                .expect("build committee service");

            for target_type in [SliverType::Primary, SliverType::Secondary] {
                let target_pair = SliverPairIndex(10);
                let recovered = cs
                    .recover_sliver(metadata.clone(), target_pair, target_type, 1)
                    .await
                    .expect("recover ok");
                match target_type {
                    SliverType::Primary => {
                        assert_eq!(
                            recovered,
                            Sliver::Primary(pairs[target_pair.0 as usize].primary.clone())
                        );
                    }
                    SliverType::Secondary => {
                        assert_eq!(
                            recovered,
                            Sliver::Secondary(pairs[target_pair.0 as usize].secondary.clone())
                        );
                    }
                }
            }
            let _ = blob_id;
        }
    }

    // Inconsistent-blob check to time InconsistencyProof generation directly at n_shards=1000
    let bad_data = deterministic_bytes(1 * MIB as usize, 0xDEAD_BEEF);
    let (bad_pairs, bad_meta) = config.encode_with_metadata(bad_data).expect("encode bad");
    let target_pair = SliverPairIndex(0);
    let target_index = target_pair.to_sliver_index::<Primary>(enc_cfg.n_shards());
    let RequiredCount::Exact(k_req) = config.n_symbols_for_recovery::<Primary>();
    let verified: Vec<_> = bad_pairs[..k_req]
        .iter()
        .map(|p| {
            p.secondary
                .recovery_symbol_for_sliver(target_pair, &config)
                .expect("sym")
        })
        .collect();
    let t_inc = Instant::now();
    let inc_proof =
        walrus_core::inconsistency::InconsistencyProof::new(target_index, verified);
    let t_inc_us = t_inc.elapsed().as_micros() as u64;
    recovery_trace::emit(
        Some("inconsistency_proof_bench_1MiB"),
        Some(1),
        Some(bad_meta.blob_id().to_string()),
        None,
        recovery_trace::RecoveryTraceEvent::SliverDecodeComplete {
            target_type: "primary",
            target_index: target_index.get(),
            n_symbols_required: k_req,
            select_ts_us: recovery_trace::now_us(),
            collected_count: k_req,
            collected_orig_count: 0,
            selected_count: k_req,
            selected_orig_count: 0,
            missing_orig_count: k_req,
            had_all_orig_available: false,
            used_all_orig: false,
            t_decode_us: 0,
            t_verify_root_us: 0,
            t_inconsistency_proof_us: t_inc_us,
            outcome: "inconsistent_synthetic",
        },
    );
    let _ = inc_proof;

    recovery_trace::flush_and_disable();
    println!("[phase2a1] wrote {}", trace_path.display());
}

async fn seed_certified_blob(
    cluster: &TestCluster<StorageNodeHandle>,
    data: Vec<u8>,
    certified_epoch: Epoch,
    seed_on_nodes: &[usize],
) -> (BlobId, Arc<VerifiedBlobMetadataWithId>, Vec<walrus_core::encoding::SliverPair>) {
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

    for &ni in seed_on_nodes {
        let node = &cluster.nodes[ni].storage_node.inner;
        node.storage
            .insert_certified_blob_info_for_test(&blob_id, &blob_info)
            .expect("insert blob info");
        node.storage
            .put_verified_metadata(&meta)
            .await
            .expect("put meta");
        for shard_idx in node.owned_shards_at_latest_epoch() {
            let pair_idx = shard_idx.to_pair_index(enc_cfg.n_shards(), &blob_id);
            let ss = node
                .storage
                .shard_storage(shard_idx)
                .await
                .expect("shard storage");
            ss.put_sliver(blob_id, Sliver::Primary(pairs[pair_idx.0 as usize].primary.clone()))
                .await
                .expect("put primary");
            ss.put_sliver(blob_id, Sliver::Secondary(pairs[pair_idx.0 as usize].secondary.clone()))
                .await
                .expect("put secondary");
        }
    }

    (blob_id, meta, pairs)
}

async fn make_4node_cluster(shards_per_node: usize) -> TestCluster<StorageNodeHandle> {
    let mut assignments: Vec<Vec<u16>> = Vec::with_capacity(4);
    for i in 0..4 {
        let start = (i * shards_per_node) as u16;
        let end = ((i + 1) * shards_per_node) as u16;
        assignments.push((start..end).collect());
    }
    let refs: Vec<&[u16]> = assignments.iter().map(|v| v.as_slice()).collect();
    let cluster: TestCluster<StorageNodeHandle> = TestCluster::<StorageNodeHandle>::builder()
        .with_shard_assignment(&refs)
        .build()
        .await
        .expect("build cluster");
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
    cluster
}

async fn run_path1_case(
    trace_name: &str,
    shards_to_wipe: usize,
    delete_metadata: bool,
) {
    let trace_path = PathBuf::from(OUT_BASE).join("traces").join(trace_name);
    recovery_trace::install_client_timing_hook();

    // 4 nodes x 8 shards = 32 shards (note: small-n mechanics trace, not Go/No-Go)
    let cluster = make_4node_cluster(8).await;
    let enc_cfg = cluster.encoding_config();
    let certified_epoch = cluster.nodes[0].storage_node.inner.current_committee_epoch();
    let mut blobs = Vec::new();
    for i in 0..6u64 {
        let size = if i < 4 { 1 * MIB } else { 4 * MIB };
        let data = deterministic_bytes(size as usize, 0x7000 + i);
        let (bid, _meta, pairs) =
            seed_certified_blob(&cluster, data, certified_epoch, &[0, 1, 2, 3]).await;
        blobs.push((bid, pairs));
    }

    // Delete slivers (and optionally metadata) on node 0 for `shards_to_wipe` shards
    let node0 = &cluster.nodes[0].storage_node;
    let node0_shards = node0.inner.owned_shards_at_latest_epoch();
    for (bid, _) in &blobs {
        for &sid in node0_shards.iter().take(shards_to_wipe) {
            let ss = node0.inner.storage.shard_storage(sid).await.expect("ss");
            ss.delete_sliver_pair_for_test(bid).expect("del pair");
        }
        if delete_metadata {
            node0
                .inner
                .storage
                .delete_metadata_for_test(bid)
                .expect("del meta");
        }
    }

    // Enable tracing right before real node recovery so startup/seeding noise is excluded.
    recovery_trace::enable_trace_file(&trace_path).expect("enable trace");

    // Drive real node_recovery::run_recovery on node 0
    let target_epoch = certified_epoch + 1;
    let mut rx = node0
        .inner
        .subscribe_to_epoch_change_sync_and_recovery_info();
    let baseline = rx.borrow().node_recovery_baseline_generation;
    let completion_slot = CompletionSlot::default();
    let _ = node_recovery::run_recovery(
        &node0.inner,
        &node0.blob_sync_handler,
        &node0.shard_sync_handler,
        &completion_slot,
        16,
        &mut rx,
        baseline,
        target_epoch,
    )
    .await;

    // Verify byte-exact restoration
    for (bid, pairs) in &blobs {
        for &sid in node0_shards.iter().take(shards_to_wipe) {
            let pair_idx = sid.to_pair_index(enc_cfg.n_shards(), bid);
            let ss = node0.inner.storage.shard_storage(sid).await.expect("ss");
            let p = ss
                .get_sliver(bid, SliverType::Primary)
                .expect("db")
                .expect("restored p");
            let s = ss
                .get_sliver(bid, SliverType::Secondary)
                .expect("db")
                .expect("restored s");
            assert_eq!(p, Sliver::Primary(pairs[pair_idx.0 as usize].primary.clone()));
            assert_eq!(
                s,
                Sliver::Secondary(pairs[pair_idx.0 as usize].secondary.clone())
            );
        }
    }

    recovery_trace::flush_and_disable();
    println!("[phase2a1] wrote {}", trace_path.display());
}

/// 2a. Path 1 (`NodeRecovery` -> `BlobSyncHandler`) traces via 4-node HTTP/TLS TestCluster.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn bench_path1_node_recovery() {
    run_path1_case("path1_node_recovery_meta_present.jsonl", 1, false).await;
    run_path1_case("path1_node_recovery_meta_deleted.jsonl", 1, true).await;
    run_path1_case("path1_node_recovery_4shards.jsonl", 4, false).await;
}

/// 2b. Path 2 (`ShardSyncHandler` -> `ShardStorage`) traces via 4-node HTTP/TLS TestCluster.
///
/// Uses a real epoch 1 -> epoch 2 ownership transition moving shard 0 from node 1 to node 0:
/// - 2a (`direct`): node 1 holds 100% of shard 0 slivers -> pure HTTP/TLS direct transfer.
/// - 2b (`partial_missing`): node 1 missing 50% of shard 0 slivers -> direct transfer + automatic
///   `pending_recover_slivers` enqueue + real erasure recovery fallback.
/// - 2c (`direct_recovery`): `directly_recover_shard = true` -> 100% erasure recovery.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn bench_path2_shard_sync() {
    recovery_trace::install_client_timing_hook();

    for (case_name, trace_file, drop_half_on_source, direct_recover) in [
        ("2a_direct", "path2a_shard_sync_direct.jsonl", false, false),
        (
            "2b_partial_missing",
            "path2b_shard_sync_partial_missing.jsonl",
            true,
            false,
        ),
        (
            "2c_direct_recovery",
            "path2c_shard_sync_direct_recovery.jsonl",
            false,
            true,
        ),
    ] {
        let trace_path = PathBuf::from(OUT_BASE).join("traces").join(trace_file);

        // Epoch 1: node 0 owns [1..8], node 1 owns [0, 8..16], node 2 owns [16..24], node 3 owns [24..32].
        let assignment: &[&[u16]] = &[
            &[1, 2, 3, 4, 5, 6, 7],
            &[0, 8, 9, 10, 11, 12, 13, 14, 15],
            &[16, 17, 18, 19, 20, 21, 22, 23],
            &[24, 25, 26, 27, 28, 29, 30, 31],
        ];
        let cluster: TestCluster<StorageNodeHandle> = TestCluster::<StorageNodeHandle>::builder()
            .with_shard_assignment(assignment)
            .build()
            .await
            .expect("build cluster");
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

        let enc_cfg = cluster.encoding_config();
        let epoch1 = cluster.nodes[0].storage_node.inner.current_committee_epoch();
        let mut blobs = Vec::new();
        for i in 0..6u64 {
            let size = if i < 4 { 1 * MIB } else { 4 * MIB };
            let data = deterministic_bytes(size as usize, 0x8000 + i);
            let (bid, _meta, pairs) =
                seed_certified_blob(&cluster, data, epoch1, &[0, 1, 2, 3]).await;
            blobs.push((bid, pairs));
        }

        // Sort blob IDs to deterministically drop every other blob from node 1's shard 0 in 2b.
        let target_shard = ShardIndex(0);
        if drop_half_on_source {
            let node1_ss0 = cluster.nodes[1]
                .storage_node
                .inner
                .storage
                .shard_storage(target_shard)
                .await
                .expect("node1 shard 0");
            for (i, (bid, _)) in blobs.iter().enumerate() {
                if i % 2 == 0 {
                    node1_ss0
                        .delete_sliver_pair_for_test(bid)
                        .expect("drop half on node 1");
                }
            }
        }

        // Construct epoch 2 committee moving shard 0 from node 1 -> node 0.
        let lookup_handle = cluster
            .lookup_service_handle
            .as_ref()
            .expect("stub lookup handle");
        let cur_comm = lookup_handle
            .committees
            .lock()
            .expect("lock")
            .current_committee()
            .clone();
        let mut next_members = cur_comm.members().to_vec();
        let n0_pk = cluster.nodes[0].public_key.clone();
        let n1_pk = cluster.nodes[1].public_key.clone();
        for m in &mut next_members {
            if m.public_key == n0_pk {
                m.shard_ids.push(target_shard);
                m.shard_ids.sort();
            } else if m.public_key == n1_pk {
                m.shard_ids.retain(|s| *s != target_shard);
            }
        }
        let next_epoch = epoch1 + 1;
        let next_committee =
            Committee::new(next_members, next_epoch, cur_comm.n_shards()).expect("next committee");
        lookup_handle.set_next_epoch_committee(next_committee);
        let advanced = lookup_handle.advance_epoch();
        assert_eq!(advanced, next_epoch);

        for node in &cluster.nodes {
            let inner = &node.storage_node.inner;
            inner
                .committee_service
                .begin_committee_change(next_epoch)
                .await
                .expect("begin committee change");
            inner
                .committee_service
                .end_committee_change(next_epoch)
                .expect("end committee change");
            let _ = inner.latest_event_epoch_sender.send(Some(next_epoch));
        }

        // Create shard 0 storage on node 0 in ActiveSync state and run real shard sync!
        let node0 = &cluster.nodes[0].storage_node;
        node0
            .inner
            .storage
            .create_storage_for_shards_for_testing(&[target_shard])
            .await
            .expect("create shard 0 on node 0");
        let ss0 = node0
            .inner
            .storage
            .shard_storage(target_shard)
            .await
            .expect("ss0");
        ss0.update_status_in_test(ShardStatus::ActiveSync)
            .await
            .expect("set ActiveSync");

        // Enable tracing right before epoch-2 shard sync so startup/seeding noise is excluded.
        recovery_trace::enable_trace_file(&trace_path).expect("enable trace");

        let task_start = Instant::now();
        let node_id_str = node0.inner.protocol_key_pair.as_ref().public().to_string();
        recovery_trace::emit(
            Some(node_id_str.as_str()),
            Some(next_epoch),
            None,
            Some(target_shard.0),
            recovery_trace::RecoveryTraceEvent::ShardSyncTaskStart {
                attempt: 1,
                directly_recover_shard: direct_recover,
            },
        );
        let (_prog, res) = ss0
            .start_sync_shard_before_epoch(
                next_epoch,
                node0.inner.clone(),
                &ShardSyncConfig::default(),
                direct_recover,
            )
            .await;
        let result_label = if res.is_ok() { "success" } else { "failed" };
        recovery_trace::emit(
            Some(node_id_str.as_str()),
            Some(next_epoch),
            None,
            Some(target_shard.0),
            recovery_trace::RecoveryTraceEvent::ShardSyncTaskEnd {
                attempt: 1,
                directly_recover_shard: direct_recover,
                result: result_label,
                duration_us: task_start.elapsed().as_micros() as u64,
            },
        );
        res.unwrap_or_else(|e| panic!("shard sync {case_name} failed: {e:?}"));

        // Verify all blobs restored on node 0's shard 0 byte-exact.
        for (bid, pairs) in &blobs {
            let pair_idx = target_shard.to_pair_index(enc_cfg.n_shards(), bid);
            let p = ss0
                .get_sliver(bid, SliverType::Primary)
                .expect("db")
                .expect("restored p");
            let s = ss0
                .get_sliver(bid, SliverType::Secondary)
                .expect("db")
                .expect("restored s");
            assert_eq!(p, Sliver::Primary(pairs[pair_idx.0 as usize].primary.clone()));
            assert_eq!(
                s,
                Sliver::Secondary(pairs[pair_idx.0 as usize].secondary.clone())
            );
        }

        recovery_trace::flush_and_disable();
        println!("[phase2a1] wrote {}", trace_path.display());
    }
}

/// 3. Paired trace-off vs trace-on overhead calibration on real `RecoverySymbolService`
/// and `RecoverSliver` at `n_shards = 1000` (10 MiB blob).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn bench_trace_overhead_calibration() {
    let out_dir = PathBuf::from(OUT_BASE).join("results");
    fs::create_dir_all(&out_dir).expect("create results dir");
    let csv_path = out_dir.join("trace_overhead.csv");
    let mut w = BufWriter::new(File::create(&csv_path).expect("create trace_overhead.csv"));
    writeln!(
        w,
        "workload,blob_label,axis,cache_state,k,n_reps,off_med_us,off_p95_us,on_med_us,on_p95_us,delta_us,overhead_pct"
    )
    .expect("header");

    let scratch_trace = PathBuf::from("/tmp/phase2a1_overhead_probe.jsonl");
    let n_shards = 1000u16;
    let enc_cfg = Arc::new(EncodingConfig::new(NonZeroU16::new(n_shards).expect("nz")));
    let config = enc_cfg.get_for_type(EncodingType::RS2);
    let blob_size = 10 * MIB;
    let sym_size = config.symbol_size_for_blob(blob_size).expect("sym_size");
    let p_len = config
        .sliver_size_for_blob::<Primary>(blob_size)
        .expect("p_len")
        .get() as usize;
    let s_len = config
        .sliver_size_for_blob::<Secondary>(blob_size)
        .expect("s_len")
        .get() as usize;
    let p_sliver = Arc::new(Sliver::Primary(SliverData::<Primary>::new(
        deterministic_bytes(p_len, 0xAAAA_0001),
        sym_size,
        SliverIndex(0),
    )));
    let s_sliver = Arc::new(Sliver::Secondary(SliverData::<Secondary>::new(
        deterministic_bytes(s_len, 0xBBBB_0002),
        sym_size,
        SliverIndex(0),
    )));
    let blob_id = BlobId([0x42; 32]);
    let mut rng = StdRng::seed_from_u64(0x2A10_0001);
    let reps = 31usize;

    for &(axis_label, ref sliver, is_primary_source) in &[
        ("primary_src", Arc::clone(&p_sliver), true),
        ("secondary_src", Arc::clone(&s_sliver), false),
    ] {
        for &cache_state in &["cold", "warm"] {
            for &k in &[1usize, 32] {
                let mut all_targets: Vec<usize> = (0..n_shards as usize).collect();
                all_targets.shuffle(&mut rng);
                let targets: Vec<SliverPairIndex> = all_targets[..k]
                    .iter()
                    .map(|&ti| {
                        let idx = SliverIndex(ti as u16);
                        if is_primary_source {
                            idx.to_pair_index::<Secondary>(NonZeroU16::new(n_shards).expect("nz"))
                        } else {
                            idx.to_pair_index::<Primary>(NonZeroU16::new(n_shards).expect("nz"))
                        }
                    })
                    .collect();

                let mut off_samples = Vec::with_capacity(reps);
                let mut on_samples = Vec::with_capacity(reps);

                for round in 0..reps {
                    let order: [bool; 2] = if (round + k) % 2 == 0 {
                        [false, true]
                    } else {
                        [true, false]
                    };
                    for &trace_on in &order {
                        if trace_on {
                            recovery_trace::enable_trace_file(&scratch_trace)
                                .expect("enable trace");
                        } else {
                            recovery_trace::flush_and_disable();
                        }

                        let rss = make_rss(8, 64, enc_cfg.clone(), "overhead_probe");
                        if cache_state == "warm" {
                            let warm_idx = SliverIndex(0);
                            let warm_pair = if is_primary_source {
                                warm_idx.to_pair_index::<Secondary>(
                                    NonZeroU16::new(n_shards).expect("nz"),
                                )
                            } else {
                                warm_idx.to_pair_index::<Primary>(
                                    NonZeroU16::new(n_shards).expect("nz"),
                                )
                            };
                            let mut s = rss.clone();
                            let _ = s
                                .ready()
                                .await
                                .expect("ready")
                                .call(RecoverySymbolRequest {
                                    blob_id,
                                    source_sliver: Arc::clone(sliver),
                                    encoding_type: EncodingType::RS2,
                                    target_pair_index: warm_pair,
                                })
                                .await
                                .expect("warm");
                        }

                        let t0 = Instant::now();
                        let mut futs = Vec::with_capacity(k);
                        for &target_pair in &targets {
                            let mut svc = rss.clone();
                            let slv = Arc::clone(sliver);
                            futs.push(async move {
                                svc.ready()
                                    .await
                                    .expect("ready")
                                    .call(RecoverySymbolRequest {
                                        blob_id,
                                        source_sliver: slv,
                                        encoding_type: EncodingType::RS2,
                                        target_pair_index: target_pair,
                                    })
                                    .await
                                    .expect("serve")
                            });
                        }
                        let _ = join_all(futs).await;
                        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
                        if trace_on {
                            recovery_trace::flush_and_disable();
                            on_samples.push(elapsed_us);
                        } else {
                            off_samples.push(elapsed_us);
                        }
                    }
                }

                let off_med = median_us(&off_samples);
                let on_med = median_us(&on_samples);
                let delta = on_med - off_med;
                let pct = if off_med > 0.0 {
                    (delta / off_med) * 100.0
                } else {
                    0.0
                };
                writeln!(
                    w,
                    "rss_service,10MiB,{axis_label},{cache_state},{k},{reps},{off_med:.2},{:.2},{on_med:.2},{:.2},{delta:.2},{pct:.2}",
                    p95_us(&off_samples),
                    p95_us(&on_samples)
                )
                .expect("write row");
            }
        }
    }

    // RecoverSliver end-to-end overhead probe (5 paired rounds, 10 MiB, 100 nodes x 10 shards)
    let (committee, _) = build_committee_1000_shards(0x2A1D, 100);
    let prev_committee =
        Committee::new(committee.members().to_vec(), 0, committee.n_shards()).expect("prev");
    let active = Arc::new(ActiveCommittees::new(committee.clone(), Some(prev_committee)));
    let data = deterministic_bytes(blob_size as usize, 0xCAFE_2A10);
    let (pairs, metadata) = config.encode_with_metadata(data).expect("encode");
    let pairs = Arc::new(pairs);
    let metadata = Arc::new(metadata);
    let rss = make_rss(8, 2000, enc_cfg.clone(), "overhead_rs");
    let mut services = HashMap::new();
    for member in committee.members() {
        let pairs = Arc::clone(&pairs);
        let rss = rss.clone();
        let shard_ids = member.shard_ids.clone();
        let enc_cfg = Arc::clone(&enc_cfg);
        let svc = tower::util::service_fn(move |req: Request| {
            let pairs = Arc::clone(&pairs);
            let rss = rss.clone();
            let shard_ids = shard_ids.clone();
            let enc_cfg = Arc::clone(&enc_cfg);
            async move {
                match req {
                    Request::ListVerifiedRecoverySymbols {
                        filter,
                        metadata,
                        target_index,
                        target_type,
                    } => {
                        let target_pair = if target_type == SliverType::Primary {
                            target_index.to_pair_index::<Primary>(enc_cfg.n_shards())
                        } else {
                            target_index.to_pair_index::<Secondary>(enc_cfg.n_shards())
                        };
                        let mut out = Vec::new();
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
                                .expect("rss");
                            if filter.accepts(&sym) {
                                sym.verify(
                                    metadata.metadata(),
                                    &enc_cfg,
                                    target_index,
                                    target_type,
                                )
                                .expect("verify");
                                out.push(sym);
                            }
                        }
                        Ok(Response::VerifiedRecoverySymbols(out))
                    }
                    other => panic!("unexpected: {other:?}"),
                }
            }
        })
        .boxed_clone();
        services.insert(member.public_key.clone(), svc);
    }

    let cs = NodeCommitteeService::builder()
        .randomness(StdRng::seed_from_u64(0x9001))
        .config(CommitteeServiceConfig {
            sliver_request_timeout: Duration::from_secs(30),
            ..Default::default()
        })
        .build_with_factory(
            StaticLookupService(active),
            InProcServiceFactory { services },
        )
        .await
        .expect("cs");

    for target_type in [SliverType::Primary, SliverType::Secondary] {
        let mut off_s = Vec::new();
        let mut on_s = Vec::new();
        let axis_name = if target_type.is_primary() {
            "primary"
        } else {
            "secondary"
        };
        for round in 0..5usize {
            let order: [bool; 2] = if round % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            };
            for &trace_on in &order {
                if trace_on {
                    recovery_trace::enable_trace_file(&scratch_trace).expect("enable trace");
                } else {
                    recovery_trace::flush_and_disable();
                }
                let t0 = Instant::now();
                let _ = cs
                    .recover_sliver(metadata.clone(), SliverPairIndex(10), target_type, 1)
                    .await
                    .expect("recover");
                let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
                if trace_on {
                    recovery_trace::flush_and_disable();
                    on_s.push(elapsed_us);
                } else {
                    off_s.push(elapsed_us);
                }
            }
        }
        let off_med = median_us(&off_s);
        let on_med = median_us(&on_s);
        let delta = on_med - off_med;
        let pct = if off_med > 0.0 {
            (delta / off_med) * 100.0
        } else {
            0.0
        };
        writeln!(
            w,
            "recover_sliver_n1000,10MiB,{axis_name},warm,1,5,{off_med:.2},{:.2},{on_med:.2},{:.2},{delta:.2},{pct:.2}",
            p95_us(&off_s),
            p95_us(&on_s)
        )
        .expect("write row");
    }

    w.flush().expect("flush");
    let _ = fs::remove_file(&scratch_trace);
    println!("[phase2a1] wrote {}", csv_path.display());
}
