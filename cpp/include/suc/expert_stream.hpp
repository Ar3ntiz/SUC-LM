// SSD expert streaming for the Metal runtime (docs/expert_streaming.md): routed MoE experts are read on demand from the
// SUC1 file into a fixed pool of GPU slots per MoE layer, under one byte budget for all pools.
//
//   pools     one shared-storage MTLBuffer per layer of S_l slots; S_l from the budget (same capacity fraction per
//             layer, at least the layer's minimum, typically top-k), slot = the largest expert's streamed bytes.
//   reads     pread on a descriptor with F_NOCACHE (no page-cache copy: the slot is the only copy), on a pool of IO
//             threads; ALL misses of a layer are issued together (the SSD needs concurrent reads), each run of adjacent
//             arrays as one read (split into <= 1 MiB pieces). The stored bytes are the kernel's operands (packed u32
//             index words, f16 row scales, mxfp4 codes / E8M0 scales, ...): no conversion.
//   policy    per layer LRU or segmented LRU (probation + protected 80 %); a pinned hot set (the most-routed experts
//             of the calibration pass, hot_experts.json of `suc compress`) is read once and never evicted.
//   prefetch  optional: prefetch(layer, ids) reads predicted experts asynchronously (e.g. the next layer's router on
//             the current hidden state); fetch() waits for a layer's pending prefetch reads before touching its slots.
//
// Codec-agnostic hook. A consumer (an expert stack of any codec) registers, per expert, the file byte ranges its kernel
// reads, and a Bind callback; when an expert is installed in a slot the stream calls bind(expert, pool, at) with the
// pool buffer and the byte offset of each registered range inside it, and the consumer points its per-expert offset
// table there (metal::SwitchLinear's StackLayout::Streamed; see MoeBlock::attach_stream). The graph's protocol per
// streamed MoE layer: encode the router, end the command buffer and wait (split_command_buffer), fetch(layer, routed
// ids) on the host, then encode the experts. Command buffers that read a layer's slots must have completed before the
// next fetch of that layer (the graphs run streamed decode with one command buffer in flight).
//
// The routed-expert payloads must stay OUT of the GPU views of the file mapping (MappedFile(ctx, f,
// routed_expert_ranges(f))): Metal makes every page of a no-copy buffer resident when a command buffer uses it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "suc/metal.hpp"

namespace suc::metal {

struct ExpertStreamOptions {
  uint64_t budget_bytes = 0;      // all slot pools together
  std::string hot_experts;        // hot_experts.json ({"layers": {"<prefix>.mlp": [counts]}}); "" = no pinned set
  double pin_fraction = 0.5;      // at most this share of the budget pinned (greedy by routing count over all layers)
  enum class Policy { LRU, SLRU } policy = Policy::SLRU;
  double protected_fraction = 0.8;   // SLRU: protected segment share of a layer's unpinned slots
  unsigned io_threads = 8;
  bool nocache = true;            // F_NOCACHE on the read descriptor
  bool prefetch = false;          // graphs: predict the next MoE layer's experts and prefetch them
  uint64_t merge_gap = 4096;      // registered ranges closer than this in the file are read as one run
  uint64_t max_read = 1u << 20;   // runs are split into reads of at most this many bytes
};

struct ExpertStreamStats {
  uint64_t fetch_calls = 0, requests = 0, hits = 0, prefetch_hits = 0, misses = 0, evictions = 0;
  uint64_t prefetch_issued = 0, prefetch_wasted = 0;
  uint64_t read_calls = 0, bytes_read = 0, sync_bytes_read = 0;
  double read_seconds = 0.0;      // sum over reads of their wall time (IO threads)
  double wait_seconds = 0.0;      // host time blocked in fetch() on reads (sync misses + pending prefetches)
  double fetch_seconds = 0.0;     // host time inside fetch() (lookup / LRU bookkeeping / binds + wait_seconds)
  double hit_rate() const { return requests ? double(hits) / double(requests) : 0.0; }
};

// File byte ranges [begin, end) of every array of every routed-expert tensor ("<prefix>.experts.<e>.<rest>"), merged
// across alignment padding only (gaps < 64 bytes). For MappedFile's exclude list.
std::vector<std::pair<uint64_t, uint64_t>> routed_expert_ranges(const Suc1File& f);

// Host-sync counters of split_command_buffer (process-wide; reset with ExpertStream::reset_stats, reported in its
// stats_json): calls, host time blocked in waitUntilCompleted, GPU time of the split command buffers.
struct SplitStats {
  uint64_t calls = 0;
  double wait_seconds = 0.0, gpu_seconds = 0.0;
};
SplitStats& split_stats();

// Ends `enc`, commits `cb` and waits for it (throws when it failed), then opens a new command buffer and concurrent
// encoder on the context's queue: the host-sync point of a streamed MoE layer. *gpu_s accumulates the GPU time.
void split_command_buffer(Context& ctx, MTL::CommandBuffer*& cb, MTL::ComputeCommandEncoder*& enc,
                          double* gpu_s = nullptr);
// The same, running `while_gpu` on the host between the commit and the wait (e.g. starting the reads of the next
// fetch group while the GPU computes this one).
void split_command_buffer(Context& ctx, MTL::CommandBuffer*& cb, MTL::ComputeCommandEncoder*& enc, double* gpu_s,
                          const std::function<void()>& while_gpu);

// Pipelined host sync for streamed decode. split_command_buffer leaves the GPU idle from the end of a layer's routing
// until the host has fetched the experts AND encoded and committed the next segment. PipelinedSync::split instead
// commits the routing segment without waiting and opens the next command buffer behind a shared-event wait, so the host
// encodes that segment (the layer's experts, the following layers up to the next routing) while the GPU still runs.
// The next split() (or finish()) commits it, waits for the routing segment, runs that segment's host action (fetch:
// slot reads and offset-table rebinding) and signals the event: the already committed buffer starts at once. Same
// kernels in the same order with the same operands: bit-identical to split_command_buffer. At most two command buffers
// are in flight and the one behind the event cannot start before the host action finished, so a layer's slots and
// offset tables are never rewritten while the GPU may read them. Needs the stream's pool bases bound before the first
// encode (ExpertStream::finalize binds every expert to slot 0 before reading the pinned set).
class PipelinedSync {
 public:
  explicit PipelinedSync(Context& ctx);
  ~PipelinedSync();
  PipelinedSync(const PipelinedSync&) = delete;
  PipelinedSync& operator=(const PipelinedSync&) = delete;
  // End of a routing segment: commit `cb` (no wait), resolve the previous split, open the next buffer behind the event.
  // `host` runs once this segment completed and before the next buffer may start. *gpu_s accumulates GPU time.
  void split(MTL::CommandBuffer*& cb, MTL::ComputeCommandEncoder*& enc, std::function<void()> host, double* gpu_s);
  // End of the encoded work when a split is pending: end + commit `cb`, resolve the pending split, wait for `cb`.
  // GPU time of `cb` itself is left to the caller (as after a plain commit / wait).
  // wait = false: commit and resolve only (the caller waits for `cb` later, e.g. a queue of decode steps).
  void finish(MTL::CommandBuffer* cb, MTL::ComputeCommandEncoder* enc, double* gpu_s, bool wait = true);
  bool pending() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

// SUC_STREAM_PIPELINE=1 enables PipelinedSync in the graphs; default off. Measured on M1 Ultra (Qwen4-35B-A3B tcq22_e8,
// 10 GB, cold): plain syncs 26.8 tok/s, pipelined with waitUntilCompleted 27.2, pipelined with the spin-polled signal
// 23.4 (GPU time per token 21 -> 31 ms): a host-signalled shared event resumes the GPU no sooner than a commit, so the
// ~0.3 ms per streamed layer stays. Kept as an opt-in for other GPUs / later work (bit-identical either way).
bool stream_pipeline_enabled();

class ExpertStream;

// Optimistic streamed decode, shared by the streamed MoE graphs (qwen4_exp / qwen4_moe, qwen3_moe, deepseek_v4,
// glm5_next; docs/optimization/QWEN4_OPTIMISTIC_DECODE.md, docs/optimization/OPTIMISTIC_DECODE_ALL_MODELS.md).
// A decode step runs in segments of several layers per command buffer with no host sync between them: each streamed
// layer's routing goes to its own row of eidx() and encode_miss_check() flags (on the GPU, against the stream's
// residency flags) the first layer whose routed experts are not all resident. After a segment the host replays the
// fetches of the layers that ran (the same fetch calls, in the same order, as plain syncs: same slot policy) and, on a
// miss at layer m, reads m's experts and re-runs the step from layer m. Buffers a layer updates in place (registered
// with add_state) are backed up on the layer's first run in the step and restored before a re-run; host-side per-layer
// counters are rewound by the graph's rewind callback. Requirements on the graph: every layer's input stays in its own
// buffer (hs[l]), other writes of a step are per position (a re-run writes the same bytes). Same kernels on the same
// operands: bit-identical to plain streamed (and resident) decode.
//
// Mode ($SUC_STREAM_OPTIMISTIC): "0" off; "auto" per decode call the faster of optimistic and plain syncs (below);
// N > 0 fixed segments of N layers; unset: the graph's default (auto or off), off when SUC_STREAM_PIPELINE=1.
// auto: the first kWarm calls run plain while the slot pool warms up after prefill; then a comparison round of 8
// blocks in ABBA order (O P P O O P P O, kBlock calls each: equal weight per mode, a linear warm-up trend cancels)
// picks the mode with the lower mean per-token wall time; every kRecheck calls a shorter round (blocks of
// kRecheckBlock) re-decides. Segment length in auto: from an EMA of the per-layer miss probability.
class OptimisticDecode {
 public:
  static constexpr uint64_t kWarm = 16, kBlock = 3, kRecheck = 256, kRecheckBlock = 2;
  // Reads the mode; on enable allocates the per-layer routing / miss buffers. psync: pipelined syncs were selected
  // (exclusive with an explicit mode). Returns enabled().
  bool configure(Context& ctx, std::size_t layers, std::size_t top_k, bool psync, bool default_auto,
                 const std::string& graph);
  bool enabled() const { return seg_ != 0; }
  bool is_auto() const { return seg_ < 0; }
  // A buffer that layer `layer` updates in place during a decode step (whole buffer backed up / restored).
  void add_state(Context& ctx, std::size_t layer, MTL::Buffer* live);
  // This decode call: optimistic (fixed mode, or auto's pick)?
  bool pick() const;
  // auto: after every decode call, the mode it used and its wall time per token.
  void record(bool used_optimistic, double seconds_per_token);
  // True while step() encodes: the graph routes streamed layer l into eidx(l) and calls encode_miss_check instead of
  // the host sync (and skips prefetch guesses).
  bool active() const { return on_; }
  BufRef eidx(std::size_t layer) const { return {eidx_.get(), layer * k_ * 4}; }
  // After the routing of streamed layer l (eidx(l)) is encoded: a barrier, then the miss check against `resident`
  // (ExpertStream::resident_flags of the layer).
  void encode_miss_check(Context& ctx, MTL::ComputeCommandEncoder* enc, std::size_t layer, MTL::Buffer* resident) const;
  // One decode step. encode(cb, enc, l0, l1) encodes layers [l0, l1) into `enc` (l0 = 0: the embedding first; l1 =
  // layers: the logits when wanted); streamed[l]: layer l's experts are streamed; fetch(l, ids) = the plain host fetch
  // of layer l (top_k ids); rewind(m) (optional) restores host-side per-layer state of layers >= m to its value at
  // the start of the step. *gpu_s accumulates GPU time. Returns after the step completed.
  using EncodeFn = std::function<void(MTL::CommandBuffer*, MTL::ComputeCommandEncoder*&, std::size_t, std::size_t)>;
  void step(Context& ctx, ExpertStream& xs, const std::vector<char>& streamed, const EncodeFn& encode,
            const std::function<void(std::size_t, const uint32_t*)>& fetch, const std::function<void(std::size_t)>& rewind,
            double* gpu_s);
  uint64_t steps() const { return steps_; }
  uint64_t replays() const { return replays_; }
  uint64_t plain_calls() const { return auto_plain_; }

 private:
  struct StateCopy {
    MTL::Buffer* live;
    std::size_t bytes;
    BufPtr backup;
  };
  std::size_t segment() const;
  bool in_round(uint64_t k) const { return k >= round_start_ && k < round_start_ + 8 * block_; }
  int seg_ = 0;   // 0 off, > 0 fixed layers per segment, -1 auto
  std::size_t layers_ = 0, k_ = 0;
  bool on_ = false, force_all_ = false;
  double q_est_ = 0.05;
  BufPtr eidx_, miss_, force_;
  std::vector<std::vector<StateCopy>> states_;
  uint64_t steps_ = 0, replays_ = 0;
  uint64_t calls_ = 0, auto_plain_ = 0, round_start_ = kWarm, block_ = kBlock;
  double sum_[2] = {0.0, 0.0};
  uint64_t n_[2] = {0, 0};
  bool best_opt_ = false;
};

class ExpertStream {
 public:
  using Range = std::pair<uint64_t, uint64_t>;   // (file offset, bytes)
  using Bind = std::function<void(uint32_t expert, MTL::Buffer* pool, const uint64_t* at)>;

  ExpertStream(Context& ctx, const Suc1File& f, const ExpertStreamOptions& opt);
  ~ExpertStream();
  ExpertStream(const ExpertStream&) = delete;
  ExpertStream& operator=(const ExpertStream&) = delete;

  // Registration (before finalize): `ranges[e]` = the byte ranges expert e's kernels read (same count for every
  // expert; sizes may differ); min_slots = the most distinct experts one call may need (top-k for one token). The
  // name keys the hot set ("model.layers.N.mlp"). Returns the layer id.
  int add_layer(const std::string& name, std::vector<std::vector<Range>> ranges, std::size_t min_slots, Bind bind);
  // Splits the budget into the per-layer pools (throws when it cannot hold every layer's minimum), allocates them and
  // reads the pinned hot set. Called by the graph after its layers are attached; fetch() calls it if needed.
  void finalize();
  bool finalized() const;

  // Makes the experts ids[0..count) (repeats allowed) of `layer` resident: hits are touched, all misses are read
  // together (blocking). Distinct unpinned ids must fit the layer's unpinned slots (max_distinct).
  void fetch(int layer, const uint32_t* ids, std::size_t count);
  // Starts asynchronous reads of the non-resident ids of `layer` (a prediction); returns the number issued.
  // busy[0..nbusy) = experts that GPU work in flight still reads: never evicted for this prefetch (the prediction
  // is truncated to the slots left).
  std::size_t prefetch(int layer, const uint32_t* ids, std::size_t count, const uint32_t* busy = nullptr,
                       std::size_t nbusy = 0);

  const ExpertStreamOptions& options() const;
  std::size_t layers() const;
  const std::string& layer_name(int layer) const;
  std::size_t num_experts(int layer) const;
  std::size_t slots(int layer) const;
  std::size_t pinned(int layer) const;
  uint64_t slot_bytes(int layer) const;
  std::size_t max_distinct(int layer) const;      // unpinned slots
  std::size_t min_max_distinct() const;           // min over layers
  std::vector<uint32_t> resident(int layer) const;   // experts in slots (pinned included), ascending
  uint64_t pool_bytes() const;                    // Σ slots · slot bytes (<= budget)
  uint64_t pinned_bytes() const;
  uint64_t expert_bytes_total() const;            // Σ over layers and experts of the registered bytes
  // GPU-visible residency of `layer`'s experts: uint32 (E,), 1 = the expert's slot holds its bytes (set when its read
  // completed or is waited for by fetch), 0 = not resident. For kernels that check routed experts without the host
  // (optimistic streamed decode). Waits for pending prefetches first only through wait_all_inflight.
  MTL::Buffer* resident_flags(int layer) const;
  // Waits for every layer's pending prefetch reads (the residency flags then describe slot contents exactly).
  void wait_all_inflight();
  // Empties every unpinned slot (waits for pending prefetches): the next fetches read from the file again. For
  // measurements that must not profit from a warm-up pass (suc1-generate --expert-cold-start). The GPU must be idle.
  void drop_unpinned();
  const ExpertStreamStats& stats() const;
  void reset_stats();
  std::string stats_json() const;                 // one JSON object (options, pools, stats)

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace suc::metal
