// SPDX-License-Identifier: Apache-2.0
// xdnac_graph.cpp — High-Performance Zero-Copy Whole-Graph Dynamic-K 1-PDI Executor for AMD XDNA1 (npu1_4col)
// Runs ALL Conv2D ops on /dev/accel/accel0 via 1 persistent Dynamic-K PDI:
//   - Full layer K in a single tile invocation with in-band epilog parameters in weights.bin
//   - Exact 48-bit Horner requant + exact scalar-LUT / 32-lane vector-interp SiLU on-chip
//   - Virtual ShimDMA im2col for 3x3 s=1 p=1 (C=32, 64, >=96) and direct DMA for 1x1 (C%128==0)
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif

// Forward declarations from xdnac_rt.cpp
struct XdnacDevice;
struct XdnacBuffer;
struct XdnacTxnCmd;

extern "C" {
XdnacDevice* xdnac_open(const char* pdi_path, const char* cu_name, uint32_t n_rows, uint32_t n_cols);
void xdnac_close(XdnacDevice* h);
XdnacBuffer* xdnac_alloc_bo(XdnacDevice* h, size_t size);
void* xdnac_bo_ptr(XdnacBuffer* buf);
uint64_t xdnac_bo_paddr(XdnacBuffer* buf);
int xdnac_bo_sync_h2d(XdnacBuffer* buf, size_t offset, size_t size);
int xdnac_bo_sync_d2h(XdnacBuffer* buf, size_t offset, size_t size);
void xdnac_free_bo(XdnacBuffer* buf);
XdnacTxnCmd* xdnac_prepare_txn(
    XdnacDevice* h, const uint32_t* txn_words, uint32_t num_words,
    XdnacBuffer** arg_bos, const uint64_t* arg_offsets, uint32_t num_args);
int xdnac_run_txn(XdnacDevice* h, XdnacTxnCmd* tc, uint32_t timeout_ms);
void xdnac_free_txn(XdnacTxnCmd* tc);
}

namespace {

constexpr int32_t INPUT_MODE_DMA_3X3 = 0;
constexpr int32_t INPUT_MODE_DMA_1X1 = 1;
constexpr int32_t INPUT_MODE_PACKED_FULLK = 2;

static inline size_t align64(size_t n) {
  return (n + 63u) & ~size_t(63u);
}

static inline int32_t aie2_srs_mul_shift(int64_t acc, int32_t mult, int32_t shift) {
  int64_t prod = acc * static_cast<int64_t>(mult);
  int64_t half = (shift > 0) ? (1LL << (shift - 1)) : 0LL;
  int64_t rounded = (prod >= 0) ? (prod + half) : (prod - half);
  int64_t mag = (rounded >= 0 ? rounded : -rounded) >> shift;
  return static_cast<int32_t>(rounded >= 0 ? mag : -mag);
}

static inline int16_t clamp_i16(int32_t v, int32_t lo, int32_t hi) {
  if (v < lo) return static_cast<int16_t>(lo);
  if (v > hi) return static_cast<int16_t>(hi);
  return static_cast<int16_t>(v);
}

struct TensorInfo {
  int32_t h, w, c;
  size_t arena_offset;                 // dense NHWC slot in act_arena (scratch copy for tensors of kind 1)
  // [xopt] kind 1: the tensor lives in the act BO: real pixel (y,x) record at p00_off + ((y*rw + x) * ps) int16,
  // logical channels = concatenation of the pieces (mem_off, n) inside the record.
  // kind 2: as kind 1, but even and odd rows are two separate records (input of a direct stride-2 convolution):
  // pixel (y,x) record at (y odd ? p_odd_off : p00_off) + (((y >> 1) * rw + x) * ps) int16.
  int32_t kind = 0;
  size_t p00_off = 0, p_odd_off = 0;
  int32_t rw = 0, ps = 0;
  std::vector<int32_t> pieces;
};

struct WorkUnitSpec {
  int32_t g_idx, row_or_j0, nt_i, c_slot;
};

struct ConvChunk {
  XdnacTxnCmd* cmd = nullptr;
  int32_t num_c_slots = 0;
  std::vector<WorkUnitSpec> units;
};

enum OpKind : int32_t {
  OP_CONV2D = 0,
  OP_ADD = 1,
  OP_CONCAT = 2,
  OP_SLICE = 3,
  OP_MAXPOOL = 4,
  OP_AVGPOOL = 5,
  OP_UPSAMPLE = 6,
  OP_SEG = 7,     // [xopt] one control-code stream of chained direct-DMA convolutions (one ioctl)
  OP_COPY = 8,    // [xopt] copy a tensor into a channel range of another one
  OP_STEM = 9,    // [xopt] vertical im2col of the (dense) graph input for the first stride-2 convolution
};

struct GraphOp {
  OpKind kind = OP_CONV2D;
  int32_t out_id = 0;
  std::vector<int32_t> in_ids;
  // Conv attributes
  int32_t input_mode = INPUT_MODE_PACKED_FULLK;
  int32_t ih = 0, iw = 0, ci = 0;
  int32_t oh = 0, ow = 0, co = 0;
  int32_t kh = 1, kw = 1, sh = 1, sw = 1;
  int32_t pt = 0, pl = 0, pb = 0, pr = 0;
  int32_t groups = 1;
  int32_t c_pad_dma = 128;
  int32_t k_chunks = 1;
  size_t a_bo_bytes = 0;
  // Add / AvgPool / Concat / Slice / Upsample attributes
  int32_t m0 = 1, s0 = 0, m1 = 1, s1 = 0;
  int32_t qmin = -32767, qmax = 32767;
  int32_t axis = 3;
  std::vector<int32_t> mults;
  std::vector<int32_t> shifts;
  std::vector<uint8_t> same_scale;
  int32_t sl_starts[4] = {0, 0, 0, 0};
  int32_t sl_ends[4] = {0, 0, 0, 0};
  int32_t sl_steps[4] = {1, 1, 1, 1};
  int32_t scale_h = 2, scale_w = 2;
  std::vector<ConvChunk> chunks;
  XdnacTxnCmd* seg_cmd = nullptr;
  int32_t seg_tiles = 0;
  int32_t copy_ch = 0;
  int32_t stem_pv = 0;                 // slot size (int16) of the stem records
  std::vector<int64_t> stem_pass;      // per pass: byte offset, first output row, row step, rows, slots per row
};

}  // namespace

struct XdnacGraphStats {
  double total_ms;
  double npu_ioctl_ms;
  double bo_sync_ms;
  double pack_im2col_ms;
  double epilogue_ms;
  double other_ops_ms;
  int32_t ert_chunks_run;
  int32_t npu_tiles_run;
};

// [xopt] YOLO (DFL) head computed on the CPU straight from the int16 records of the graph outputs.
struct XoYoloMap {
  int32_t tid = 0;
  std::vector<int32_t> off;            // memory offset (int16) of every logical channel inside the pixel record
  std::vector<float> lut_exp;          // exp(-(k * scale)), k = 0..65535 (softmax relative to the largest bin)
  std::vector<float> lut_sig;          // sigmoid(q * scale), q = -32768..32767
};
struct XoYolo {
  int32_t reg = 0, nc = 0;
  size_t n = 0;                        // anchors
  std::vector<XoYoloMap> maps;
  std::vector<float> anchors, strides, w;
};

struct XdnacGraphRunner {
  std::unique_ptr<XoYolo> yolo;
  std::vector<double> prof;            // per step: accumulated [pack, sync, npu, epilog/other] ms
  XdnacDevice* dev = nullptr;
  XdnacBuffer* wt_bo = nullptr;
  XdnacBuffer* tile_a_bo = nullptr;
  XdnacBuffer* tile_c_bo = nullptr;
  XdnacBuffer* act_bo = nullptr;
  uint8_t* act_ptr = nullptr;
  size_t act_bytes = 0;
  int16_t* tile_a_ptr = nullptr;
  int16_t* tile_c_i16_ptr = nullptr;

  int32_t M_t = 256, N_t = 128;
  size_t tile_c_elems = 256 * 128;
  size_t max_a_bo_bytes = 0;

  std::vector<uint8_t> txns_blob;
  std::vector<uint8_t> act_arena;
  std::vector<TensorInfo> tensors;
  std::vector<GraphOp> ops;

  ~XdnacGraphRunner() {
    for (auto& op : ops) {
      for (auto& ch : op.chunks) {
        if (ch.cmd) xdnac_free_txn(ch.cmd);
      }
      if (op.seg_cmd) xdnac_free_txn(op.seg_cmd);
    }
    if (act_bo) xdnac_free_bo(act_bo);
    if (tile_a_bo) xdnac_free_bo(tile_a_bo);
    if (tile_c_bo) xdnac_free_bo(tile_c_bo);
    if (wt_bo) xdnac_free_bo(wt_bo);
    if (dev) xdnac_close(dev);
  }
};

// Debug switches (environment): on only when set to "1".
static bool env_on(const char* name) {
  const char* v = std::getenv(name);
  return v != nullptr && std::strcmp(v, "1") == 0;
}

// ---- [xopt] tensors in the act BO ---------------------------------------------------------------------------------
// Byte ranges of the act BO that hold the tensor (1 range, or 2 for the split layout).
static int xo_spans(const TensorInfo& t, size_t* lo, size_t* len) {
  int32_t pmin = INT32_MAX, pmax = 0;
  for (size_t i = 0; i + 1 < t.pieces.size(); i += 2) {
    pmin = std::min(pmin, t.pieces[i]);
    pmax = std::max(pmax, t.pieces[i] + t.pieces[i + 1]);
  }
  auto one = [&](size_t base, int32_t rows, int k) {
    const size_t first = base + static_cast<size_t>(pmin) * 2;
    const size_t last = base + ((static_cast<size_t>(rows - 1) * t.rw + (t.w - 1)) * t.ps + pmax) * 2;
    lo[k] = first & ~static_cast<size_t>(63);
    len[k] = ((last + 63) & ~static_cast<size_t>(63)) - lo[k];
  };
  if (t.kind != 2) { one(t.p00_off, t.h, 0); return 1; }
  one(t.p00_off, (t.h + 1) / 2, 0);
  if (t.h < 2) return 1;
  one(t.p_odd_off, t.h / 2, 1);
  return 2;
}

// Cache-line flush of a range of the act BO (same effect as bo::sync, but clflushopt is not serializing).
static inline void xo_flush(XdnacGraphRunner* g, size_t lo, size_t len) {
  static const int no_flush = env_on("XO_NOFLUSH") ? 1 : 0;   // experiment: is the NPU's DMA cache-coherent?
  if (no_flush) return;
  const char* p = reinterpret_cast<const char*>(g->act_ptr) + lo;
  const char* e = p + len;
  for (; p < e; p += 64) _mm_clflushopt(const_cast<char*>(p));
  _mm_mfence();
}

static void xo_flush_t(XdnacGraphRunner* g, int32_t id) {
  const TensorInfo& t = g->tensors[id];
  if (t.kind == 0) return;
  size_t lo[2], len[2];
  const int n = xo_spans(t, lo, len);
  for (int i = 0; i < n; ++i) xo_flush(g, lo[i], len[i]);
}

// Record of pixel (y, 0) of an act-BO tensor.
static inline int16_t* xo_rowp(XdnacGraphRunner* g, const TensorInfo& t, int32_t y) {
  if (t.kind == 2)
    return reinterpret_cast<int16_t*>(g->act_ptr + ((y & 1) ? t.p_odd_off : t.p00_off)) + static_cast<size_t>(y >> 1) * t.rw * t.ps;
  return reinterpret_cast<int16_t*>(g->act_ptr + t.p00_off) + static_cast<size_t>(y) * t.rw * t.ps;
}

// Strided access to the logical channels [ch_lo, ch_lo + c) of a tensor when they are contiguous in memory.
struct XoT {
  int16_t* e0 = nullptr; int16_t* o0 = nullptr;   // channel ch_lo of pixel (0,0) / (1,0)
  size_t pitch = 0;                                // int16 per row (split layout: per two rows)
  int32_t ps = 0, h = 0, w = 0, c = 0, split = 0;
  bool ok = false;
  bool bo = false;                                 // lives in the act BO (shared with the device, needs flushes)
  inline int16_t* row(int32_t y) const {
    return split ? ((y & 1) ? o0 : e0) + static_cast<size_t>(y >> 1) * pitch : e0 + static_cast<size_t>(y) * pitch;
  }
};

static XoT xo_acc(XdnacGraphRunner* g, int32_t id, int32_t ch_lo = 0, int32_t ch_n = -1) {
  const TensorInfo& t = g->tensors[id];
  if (ch_n < 0) ch_n = t.c;
  XoT v; v.h = t.h; v.w = t.w; v.c = ch_n;
  if (t.kind == 0) {
    v.e0 = reinterpret_cast<int16_t*>(g->act_arena.data() + t.arena_offset) + ch_lo;
    v.pitch = static_cast<size_t>(t.w) * t.c; v.ps = t.c; v.ok = true;
    return v;
  }
  int32_t pos = 0, mem = -1;
  for (size_t k = 0; k + 1 < t.pieces.size(); k += 2) {
    if (ch_lo >= pos && ch_lo + ch_n <= pos + t.pieces[k + 1]) { mem = t.pieces[k] + ch_lo - pos; break; }
    pos += t.pieces[k + 1];
  }
  if (mem < 0) return v;
  v.ps = t.ps; v.pitch = static_cast<size_t>(t.rw) * t.ps; v.split = (t.kind == 2); v.bo = true;
  v.e0 = reinterpret_cast<int16_t*>(g->act_ptr + t.p00_off) + mem;
  v.o0 = reinterpret_cast<int16_t*>(g->act_ptr + t.p_odd_off) + mem;
  v.ok = true;
  return v;
}

// Flush exactly the cache lines that hold the channels of view `v` in the pixels x0 .. x0 + nx of the rows
// y0 .. y0 + ny (the whole-tensor flush also walks the padding and the other channels of a shared record).
static void xo_flush_v(const XoT& v, int32_t y0 = 0, int32_t ny = -1, int32_t x0 = 0, int32_t nx = -1) {
  static const int no_flush = env_on("XO_NOFLUSH") ? 1 : 0;
  if (no_flush || !v.bo) return;
  if (ny < 0) ny = v.h;
  if (nx < 0) nx = v.w;
  const size_t nb = static_cast<size_t>(v.c) * 2, pb = static_cast<size_t>(v.ps) * 2;
  auto range = [](const char* p, size_t len) {
    const char* e = p + len;
    for (p = reinterpret_cast<const char*>(reinterpret_cast<uintptr_t>(p) & ~static_cast<uintptr_t>(63)); p < e; p += 64)
      _mm_clflushopt(const_cast<char*>(p));
  };
  #pragma omp parallel for schedule(static) if(static_cast<size_t>(ny) * nx * nb >= (1u << 20))
  for (int32_t y = y0; y < y0 + ny; ++y) {
    const char* r = reinterpret_cast<const char*>(v.row(y)) + static_cast<size_t>(x0) * pb;
    if (nb + 64 > pb) { range(r, (static_cast<size_t>(nx) - 1) * pb + nb); continue; }
    for (int32_t x = 0; x < nx; ++x) range(r + static_cast<size_t>(x) * pb, nb);
  }
  _mm_mfence();
}

// Can the channels of view `v` be written with non-temporal stores of `al` bytes? (Whole pieces of `al` bytes at
// aligned addresses; the lines must have been dropped from the cache before - xo_flush_v - so that the data goes
// straight to memory, where the device reads it, and no flush is needed afterwards.)
static inline bool xo_nt_ok(const XoT& v, size_t al) {
  static const int no_nt = env_on("XO_NONT") ? 1 : 0;
  if (no_nt || !v.bo || (static_cast<size_t>(v.ps) * 2) % al || (v.pitch * 2) % al) return false;
  if (reinterpret_cast<uintptr_t>(v.e0) % al) return false;
  return !v.split || reinterpret_cast<uintptr_t>(v.o0) % al == 0;
}

// Make the dense scratch copy of tensor `id` current (no-op for dense tensors).
static void xo_gather(XdnacGraphRunner* g, int32_t id) {
  const TensorInfo& t = g->tensors[id];
  if (t.kind == 0) return;
  xo_flush_t(g, id);
  int16_t* dst = reinterpret_cast<int16_t*>(g->act_arena.data() + t.arena_offset);
  const size_t np = t.pieces.size() / 2;
  const bool whole = (np == 1 && t.pieces[1] == t.ps);
  #pragma omp parallel for schedule(static) if(static_cast<size_t>(t.h) * t.w * t.c >= 65536)
  for (int32_t y = 0; y < t.h; ++y) {
    const int16_t* srow = xo_rowp(g, t, y);
    int16_t* drow = dst + static_cast<size_t>(y) * t.w * t.c;
    if (whole) {
      memcpy(drow, srow + t.pieces[0], static_cast<size_t>(t.w) * t.c * sizeof(int16_t));
      continue;
    }
    for (int32_t x = 0; x < t.w; ++x) {
      const int16_t* sp = srow + static_cast<size_t>(x) * t.ps;
      int16_t* dp = drow + static_cast<size_t>(x) * t.c;
      for (size_t k = 0; k < np; ++k) {
        memcpy(dp, sp + t.pieces[2 * k], static_cast<size_t>(t.pieces[2 * k + 1]) * sizeof(int16_t));
        dp += t.pieces[2 * k + 1];
      }
    }
  }
}

// Write dense src [h, w, src_c] into the logical channels [ch_lo, ch_lo + src_c) of tensor `id`.
static void xo_scatter(XdnacGraphRunner* g, int32_t id, const int16_t* src, int32_t src_c, int32_t ch_lo) {
  const TensorInfo& t = g->tensors[id];
  if (t.kind == 0) {
    int16_t* dst = reinterpret_cast<int16_t*>(g->act_arena.data() + t.arena_offset);
    if (dst == src && src_c == t.c) return;
    const size_t HW = static_cast<size_t>(t.h) * t.w;
    for (size_t px = 0; px < HW; ++px)
      memcpy(dst + px * t.c + ch_lo, src + px * src_c, static_cast<size_t>(src_c) * sizeof(int16_t));
    return;
  }
  std::vector<int32_t> segs;   // (mem_off, src_off, n)
  int32_t pos = 0;
  for (size_t k = 0; k + 1 < t.pieces.size(); k += 2) {
    const int32_t a = std::max(ch_lo, pos), b = std::min(ch_lo + src_c, pos + t.pieces[k + 1]);
    if (a < b) { segs.push_back(t.pieces[k] + a - pos); segs.push_back(a - ch_lo); segs.push_back(b - a); }
    pos += t.pieces[k + 1];
  }
  // Drop stale cache lines first: neighbouring bytes of the same lines may have been written by the device.
  xo_flush_t(g, id);
  const size_t ns = segs.size() / 3;
  const bool whole = (ns == 1 && segs[2] == t.ps && src_c == t.ps);
  #pragma omp parallel for schedule(static) if(static_cast<size_t>(t.h) * t.w * src_c >= 65536)
  for (int32_t y = 0; y < t.h; ++y) {
    int16_t* drow = xo_rowp(g, t, y);
    const int16_t* srow = src + static_cast<size_t>(y) * t.w * src_c;
    if (whole) {
      memcpy(drow, srow, static_cast<size_t>(t.w) * src_c * sizeof(int16_t));
      continue;
    }
    for (int32_t x = 0; x < t.w; ++x) {
      int16_t* dp = drow + static_cast<size_t>(x) * t.ps;
      const int16_t* sp = srow + static_cast<size_t>(x) * src_c;
      for (size_t k = 0; k < ns; ++k)
        memcpy(dp + segs[3 * k], sp + segs[3 * k + 1], static_cast<size_t>(segs[3 * k + 2]) * sizeof(int16_t));
    }
  }
  xo_flush_t(g, id);
}

// ---- [xopt] CPU operators directly on the strided storage (no dense copies), AVX2 --------------------------------
// 8 x int32: sign(a) * ((|a| * m + half) >> s)  ==  aie2_srs_mul_shift (m >= 0, result fits int32)
static inline __m256i xo_srs8(__m256i a, __m256i m, __m256i half, __m128i sh) {
  const __m256i ab = _mm256_abs_epi32(a);
  __m256i ev = _mm256_mul_epu32(ab, m);
  __m256i od = _mm256_mul_epu32(_mm256_srli_epi64(ab, 32), m);
  ev = _mm256_srl_epi64(_mm256_add_epi64(ev, half), sh);
  od = _mm256_srl_epi64(_mm256_add_epi64(od, half), sh);
  return _mm256_sign_epi32(_mm256_blend_epi32(ev, _mm256_slli_epi64(od, 32), 0xAA), a);
}

static inline void xo_store8(int16_t* d, __m256i v, __m256i lo, __m256i hi) {
  v = _mm256_min_epi32(_mm256_max_epi32(v, lo), hi);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(d),
                   _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}

static inline __m256i xo_load8(const int16_t* p) {
  return _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

struct XoSrs {
  __m256i m, half; __m128i sh; int32_t mi, si;
  XoSrs(int32_t mult, int32_t shift) : mi(mult), si(shift) {
    m = _mm256_set1_epi64x(static_cast<uint32_t>(mult));
    half = _mm256_set1_epi64x(shift > 0 ? (1LL << (shift - 1)) : 0LL);
    sh = _mm_cvtsi32_si128(shift);
  }
};

static bool xo_add_fast(XdnacGraphRunner* g, const GraphOp& op) {
  XoT a = xo_acc(g, op.in_ids[0]), b = xo_acc(g, op.in_ids[1]), o = xo_acc(g, op.out_id);
  if (!a.ok || !b.ok || !o.ok || op.m0 < 0 || op.m1 < 0) return false;
  xo_flush_t(g, op.in_ids[0]); xo_flush_t(g, op.in_ids[1]); xo_flush_t(g, op.out_id);
  const int32_t C = o.c, C8 = C & ~7;
  const XoSrs s0(op.m0, op.s0), s1(op.m1, op.s1);
  const __m256i vlo = _mm256_set1_epi32(op.qmin), vhi = _mm256_set1_epi32(op.qmax);
  #pragma omp parallel for schedule(static) if(static_cast<size_t>(o.h) * o.w * C >= 32768)
  for (int32_t y = 0; y < o.h; ++y) {
    const int16_t* pa = a.row(y);
    const int16_t* pb = b.row(y);
    int16_t* po = o.row(y);
    for (int32_t x = 0; x < o.w; ++x, pa += a.ps, pb += b.ps, po += o.ps) {
      int32_t c = 0;
      for (; c < C8; c += 8) {
        const __m256i r = _mm256_add_epi32(xo_srs8(xo_load8(pa + c), s0.m, s0.half, s0.sh),
                                           xo_srs8(xo_load8(pb + c), s1.m, s1.half, s1.sh));
        xo_store8(po + c, r, vlo, vhi);
      }
      for (; c < C; ++c)
        po[c] = clamp_i16(aie2_srs_mul_shift(pa[c], op.m0, op.s0) + aie2_srs_mul_shift(pb[c], op.m1, op.s1), op.qmin, op.qmax);
    }
  }
  xo_flush_t(g, op.out_id);
  return true;
}

static bool xo_pool_fast(XdnacGraphRunner* g, const GraphOp& op) {
  XoT in = xo_acc(g, op.in_ids[0]), o = xo_acc(g, op.out_id);
  if (!in.ok || !o.ok || op.kh * op.kw > 64 || (op.kind == OP_AVGPOOL && op.m0 < 0)) return false;
  xo_flush_v(in); xo_flush_v(o);
  const int32_t C = o.c;
  const bool is_max = (op.kind == OP_MAXPOOL);
  const bool nt = xo_nt_ok(o, is_max ? 32 : 16);
  const XoSrs sr(op.m0, op.s0);
  const __m256i vlo = _mm256_set1_epi32(op.qmin), vhi = _mm256_set1_epi32(op.qmax);
  const bool nts = nt;                      // (`nt` below counts the taps of a pixel)
  // AVGPOOL fast path, 16 channels per step: pairs of taps are added into 32-bit lanes by unpack + madd; with a
  // power-of-two multiplier the rounding  sign(a) * ((|a| * m + half) >> s)  is  sign(a) * ((|a| + h2) >> k).
  const bool p2 = !is_max && op.m0 > 0 && (op.m0 & (op.m0 - 1)) == 0 && op.s0 > __builtin_ctz(op.m0);
  const int32_t k2 = p2 ? op.s0 - __builtin_ctz(op.m0) : 0;
  const __m256i vh2 = _mm256_set1_epi32(p2 ? (1 << (k2 - 1)) : 0), one16 = _mm256_set1_epi16(1);
  const __m128i vk2 = _mm_cvtsi32_si128(k2);
  const bool nts32 = nts && xo_nt_ok(o, 32);
  #pragma omp parallel for schedule(static) if(static_cast<size_t>(o.h) * o.w * C * op.kh * op.kw >= 262144)
  for (int32_t oy = 0; oy < o.h; ++oy) {
    const int16_t* taps[64];
    int16_t* po = o.row(oy);
    for (int32_t ox = 0; ox < o.w; ++ox, po += o.ps) {
      int nt = 0;
      for (int32_t ky = 0; ky < op.kh; ++ky) {
        const int32_t iy = oy * op.sh - op.pt + ky;
        if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(in.h)) continue;
        const int16_t* r = in.row(iy);
        for (int32_t kx = 0; kx < op.kw; ++kx) {
          const int32_t ix = ox * op.sw - op.pl + kx;
          if (static_cast<uint32_t>(ix) < static_cast<uint32_t>(in.w)) taps[nt++] = r + static_cast<size_t>(ix) * in.ps;
        }
      }
      int32_t c = 0;
      if (is_max) {
        for (; c + 16 <= C; c += 16) {
          __m256i v = _mm256_set1_epi16(-32768);
          for (int k = 0; k < nt; ++k)
            v = _mm256_max_epi16(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(taps[k] + c)));
          if (nts) _mm256_stream_si256(reinterpret_cast<__m256i*>(po + c), v);
          else _mm256_storeu_si256(reinterpret_cast<__m256i*>(po + c), v);
        }
        for (; c < C; ++c) {
          int16_t v = -32768;
          for (int k = 0; k < nt; ++k) v = std::max(v, taps[k][c]);
          po[c] = v;
        }
      } else {
        if (p2 && nt >= 1) {
          const __m256i z = _mm256_setzero_si256();
          for (; c + 16 <= C; c += 16) {
            __m256i lo = z, hi = z;
            for (int k = 0; k < nt; k += 2) {
              const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(taps[k] + c));
              const __m256i b = (k + 1 < nt) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(taps[k + 1] + c)) : z;
              lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), one16));
              hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), one16));
            }
            lo = _mm256_sign_epi32(_mm256_srl_epi32(_mm256_add_epi32(_mm256_abs_epi32(lo), vh2), vk2), lo);
            hi = _mm256_sign_epi32(_mm256_srl_epi32(_mm256_add_epi32(_mm256_abs_epi32(hi), vh2), vk2), hi);
            lo = _mm256_min_epi32(_mm256_max_epi32(lo, vlo), vhi);
            hi = _mm256_min_epi32(_mm256_max_epi32(hi, vlo), vhi);
            const __m256i r = _mm256_packs_epi32(lo, hi);
            if (nts32) _mm256_stream_si256(reinterpret_cast<__m256i*>(po + c), r);
            else _mm256_storeu_si256(reinterpret_cast<__m256i*>(po + c), r);
          }
        }
        for (; c + 8 <= C; c += 8) {
          __m256i v = _mm256_setzero_si256();
          for (int k = 0; k < nt; ++k) v = _mm256_add_epi32(v, xo_load8(taps[k] + c));
          v = _mm256_min_epi32(_mm256_max_epi32(xo_srs8(v, sr.m, sr.half, sr.sh), vlo), vhi);
          const __m128i r = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
          if (nts) _mm_stream_si128(reinterpret_cast<__m128i*>(po + c), r);
          else _mm_storeu_si128(reinterpret_cast<__m128i*>(po + c), r);
        }
        for (; c < C; ++c) {
          int32_t v = 0;
          for (int k = 0; k < nt; ++k) v += taps[k][c];
          po[c] = clamp_i16(aie2_srs_mul_shift(v, op.m0, op.s0), op.qmin, op.qmax);
        }
      }
    }
    if (nts) _mm_sfence();
  }
  if (!nts || C % (is_max ? 16 : 8)) xo_flush_v(o);     // (the scalar tail of the channels is stored normally)
  return true;
}

// Pixel-wise copies: UPSAMPLE (nearest), SLICE (unit steps), COPY (into a channel range of the output).
static bool xo_move_fast(XdnacGraphRunner* g, const GraphOp& op) {
  const TensorInfo& ot = g->tensors[op.out_id];
  const TensorInfo& it = g->tensors[op.in_ids[0]];
  XoT in, o;
  int32_t y0 = 0, x0 = 0, sy = 1, sx = 1;
  if (op.kind == OP_UPSAMPLE) {
    in = xo_acc(g, op.in_ids[0]); o = xo_acc(g, op.out_id); sy = op.scale_h; sx = op.scale_w;
  } else if (op.kind == OP_COPY) {
    in = xo_acc(g, op.in_ids[0]); o = xo_acc(g, op.out_id, op.copy_ch, it.c);
  } else {
    if (op.sl_steps[1] != 1 || op.sl_steps[2] != 1 || op.sl_steps[3] != 1) return false;
    in = xo_acc(g, op.in_ids[0], op.sl_starts[3], ot.c); o = xo_acc(g, op.out_id);
    y0 = op.sl_starts[1]; x0 = op.sl_starts[2];
  }
  if (!in.ok || !o.ok) return false;
  xo_flush_v(in, y0, (ot.h + sy - 1) / sy, x0, (ot.w + sx - 1) / sx);
  xo_flush_v(o);
  const size_t nb = static_cast<size_t>(o.c) * sizeof(int16_t);
  const bool nts = xo_nt_ok(o, 32) && nb % 32 == 0;
  auto put = [nts](int16_t* d, const int16_t* s_, size_t n) {
    if (!nts) { memcpy(d, s_, n); return; }
    for (size_t i = 0; i < n; i += 32)
      _mm256_stream_si256(reinterpret_cast<__m256i*>(reinterpret_cast<char*>(d) + i),
                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(reinterpret_cast<const char*>(s_) + i)));
  };
  #pragma omp parallel for schedule(static) if(static_cast<size_t>(ot.h) * ot.w * o.c >= 262144)
  for (int32_t y = 0; y < ot.h; ++y) {
    const int16_t* pi = in.row(y0 + y / sy) + static_cast<size_t>(x0) * in.ps;
    int16_t* po = o.row(y);
    if (sx == 1 && in.ps == o.c && o.ps == o.c) {
      put(po, pi, nb * ot.w);
    } else {
      for (int32_t x = 0; x < ot.w; ++x)
        put(po + static_cast<size_t>(x) * o.ps, pi + static_cast<size_t>(x / sx) * in.ps, nb);
    }
    if (nts) _mm_sfence();
  }
  if (!nts) xo_flush_v(o);
  return true;
}

// STEM: the first convolution (3x3, stride 2, pad 1) reads the image through the shim DMA like a 1x1 convolution
// from "vertical im2col" records: slot (r, x + 1) holds, for the output row y0 = first + r * step, the pixels
// (2*y0 - 1 + kh, x) for kh = 0..2 at the int16 offsets 4 * kh (rows outside the image are never written = zero).
// The DMA reads three neighbouring slots per output pixel, two slots apart. Only the CPU writes these records.
// Each kh takes 4 int16: the image channels (at most 4, the compiler guarantees it) and zero padding (weight 0).
static void xo_stem(XdnacGraphRunner* g, const GraphOp& op) {
  const TensorInfo& t = g->tensors[op.in_ids[0]];
  const size_t px_bytes = static_cast<size_t>(std::min<int32_t>(t.c, 4)) * sizeof(int16_t);
  const int16_t* src = reinterpret_cast<const int16_t*>(g->act_arena.data() + t.arena_offset);
  const int32_t pv = op.stem_pv;
  for (size_t k = 0; k + 4 < op.stem_pass.size(); k += 5) {
    const size_t v_off = static_cast<size_t>(op.stem_pass[k]);
    const int32_t y_first = static_cast<int32_t>(op.stem_pass[k + 1]), y_step = static_cast<int32_t>(op.stem_pass[k + 2]);
    const int32_t rows = static_cast<int32_t>(op.stem_pass[k + 3]);
    const size_t pitch = static_cast<size_t>(op.stem_pass[k + 4]) * pv;
    int16_t* v = reinterpret_cast<int16_t*>(g->act_ptr + v_off);
    #pragma omp parallel for schedule(static)
    for (int32_t r = 0; r < rows; ++r) {
      const int32_t y0 = y_first + r * y_step;
      for (int32_t kh = 0; kh < 3; ++kh) {
        const int32_t y = 2 * y0 - 1 + kh;
        if (y < 0 || y >= t.h) continue;
        const int16_t* sp = src + static_cast<size_t>(y) * t.w * t.c;
        int16_t* d = v + static_cast<size_t>(r) * pitch + pv + 4 * kh;
        for (int32_t x = 0; x < t.w; ++x, sp += t.c, d += pv) memcpy(d, sp, px_bytes);
      }
    }
    xo_flush(g, v_off & ~static_cast<size_t>(63), ((static_cast<size_t>(rows) * pitch * 2 + (v_off & 63) + 63) & ~static_cast<size_t>(63)));
  }
}

static bool read_file_bytes(const char* path, std::vector<uint8_t>& out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  size_t sz = static_cast<size_t>(f.tellg());
  f.seekg(0, std::ios::beg);
  out.resize(sz);
  return sz == 0 || static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

extern "C" {

XdnacGraphRunner* xdnac_graph_create(
    const char* pdi_path,
    const char* weights_path,
    const char* txns_path,
    int32_t M_t, int32_t N_t,
    size_t max_a_bo_bytes, int32_t max_c_slots,
    size_t arena_bytes) {
  auto* g = new XdnacGraphRunner();
  g->M_t = M_t;
  g->N_t = N_t;
  g->tile_c_elems = static_cast<size_t>(M_t) * N_t;
  g->max_a_bo_bytes = std::max<size_t>(4096, align64(max_a_bo_bytes));

  g->dev = xdnac_open(pdi_path, "DPU", 4, 4);
  if (!g->dev) { delete g; return nullptr; }

  std::vector<uint8_t> wt_bytes;
  if (!read_file_bytes(weights_path, wt_bytes) ||
      !read_file_bytes(txns_path, g->txns_blob)) {
    fprintf(stderr, "[xdnac_graph] Failed to read package binary files\n");
    delete g;
    return nullptr;
  }

  size_t wt_sz = std::max<size_t>(wt_bytes.size(), 4096);
  size_t c_bo_sz = std::max<size_t>(1, max_c_slots) * g->tile_c_elems * sizeof(int16_t);
  g->wt_bo = xdnac_alloc_bo(g->dev, wt_sz);
  g->tile_a_bo = xdnac_alloc_bo(g->dev, g->max_a_bo_bytes);
  g->tile_c_bo = xdnac_alloc_bo(g->dev, c_bo_sz);
  if (!g->wt_bo || !g->tile_a_bo || !g->tile_c_bo) {
    fprintf(stderr, "[xdnac_graph] Failed to allocate persistent BOs\n");
    delete g;
    return nullptr;
  }

  if (!wt_bytes.empty()) {
    memcpy(xdnac_bo_ptr(g->wt_bo), wt_bytes.data(), wt_bytes.size());
    xdnac_bo_sync_h2d(g->wt_bo, 0, wt_bytes.size());
  }
  g->tile_a_ptr = reinterpret_cast<int16_t*>(xdnac_bo_ptr(g->tile_a_bo));
  g->tile_c_i16_ptr = reinterpret_cast<int16_t*>(xdnac_bo_ptr(g->tile_c_bo));
  memset(g->tile_a_ptr, 0, g->max_a_bo_bytes);
  g->act_arena.assign(arena_bytes + 64, 0);
  return g;
}

void xdnac_graph_destroy(XdnacGraphRunner* g) {
  delete g;
}

void xdnac_graph_add_tensor(XdnacGraphRunner* g, int32_t h, int32_t w, int32_t c, size_t arena_offset) {
  g->tensors.push_back(TensorInfo{h, w, c, arena_offset});
}

int32_t xdnac_graph_add_conv(
    XdnacGraphRunner* g,
    int32_t in_id, int32_t out_id,
    int32_t input_mode,
    int32_t ih, int32_t iw, int32_t ci,
    int32_t oh, int32_t ow, int32_t co,
    int32_t kh, int32_t kw, int32_t sh, int32_t sw,
    int32_t pt, int32_t pl, int32_t pb, int32_t pr,
    int32_t groups, int32_t c_pad_dma, int32_t k_chunks,
    size_t a_bo_bytes) {
  GraphOp op;
  op.kind = OP_CONV2D;
  op.in_ids = {in_id};
  op.out_id = out_id;
  op.input_mode = input_mode;
  op.ih = ih; op.iw = iw; op.ci = ci;
  op.oh = oh; op.ow = ow; op.co = co;
  op.kh = kh; op.kw = kw; op.sh = sh; op.sw = sw;
  op.pt = pt; op.pl = pl; op.pb = pb; op.pr = pr;
  op.groups = groups;
  op.c_pad_dma = c_pad_dma;
  op.k_chunks = k_chunks;
  op.a_bo_bytes = a_bo_bytes;
  int32_t idx = static_cast<int32_t>(g->ops.size());
  g->ops.push_back(std::move(op));
  return idx;
}

int xdnac_graph_add_conv_chunk(
    XdnacGraphRunner* g, int32_t op_idx,
    size_t txn_byte_off, uint32_t txn_words,
    int32_t num_c_slots,
    const int32_t* units_flat, int32_t unit_count) {
  ConvChunk ch;
  ch.num_c_slots = num_c_slots;
  ch.units.resize(unit_count);
  for (int i = 0; i < unit_count; ++i) {
    ch.units[i] = WorkUnitSpec{
        units_flat[4 * i], units_flat[4 * i + 1], units_flat[4 * i + 2], units_flat[4 * i + 3]};
  }
  const uint32_t* txn_ptr = reinterpret_cast<const uint32_t*>(g->txns_blob.data() + txn_byte_off);
  XdnacBuffer* bos[3] = {g->tile_a_bo, g->wt_bo, g->tile_c_bo};
  uint64_t offs[3] = {0, 0, 0};
  ch.cmd = xdnac_prepare_txn(g->dev, txn_ptr, txn_words, bos, offs, 3);
  if (!ch.cmd) return -1;
  g->ops[op_idx].chunks.push_back(std::move(ch));
  return 0;
}

void xdnac_graph_add_add(
    XdnacGraphRunner* g, int32_t in0, int32_t in1, int32_t out_id,
    int32_t m0, int32_t s0, int32_t m1, int32_t s1, int32_t qmin, int32_t qmax) {
  GraphOp op;
  op.kind = OP_ADD;
  op.in_ids = {in0, in1};
  op.out_id = out_id;
  op.m0 = m0; op.s0 = s0; op.m1 = m1; op.s1 = s1;
  op.qmin = qmin; op.qmax = qmax;
  g->ops.push_back(std::move(op));
}

void xdnac_graph_add_concat(
    XdnacGraphRunner* g, const int32_t* in_ids, int32_t n_in, int32_t out_id,
    int32_t axis, const int32_t* mults, const int32_t* shifts,
    const uint8_t* same_scale, int32_t qmin, int32_t qmax) {
  GraphOp op;
  op.kind = OP_CONCAT;
  op.in_ids.assign(in_ids, in_ids + n_in);
  op.out_id = out_id;
  op.axis = axis;
  op.mults.assign(mults, mults + n_in);
  op.shifts.assign(shifts, shifts + n_in);
  op.same_scale.assign(same_scale, same_scale + n_in);
  op.qmin = qmin; op.qmax = qmax;
  g->ops.push_back(std::move(op));
}

void xdnac_graph_add_slice(
    XdnacGraphRunner* g, int32_t in_id, int32_t out_id,
    const int32_t* starts4, const int32_t* ends4, const int32_t* steps4) {
  GraphOp op;
  op.kind = OP_SLICE;
  op.in_ids = {in_id};
  op.out_id = out_id;
  for (int i = 0; i < 4; ++i) {
    op.sl_starts[i] = starts4[i];
    op.sl_ends[i] = ends4[i];
    op.sl_steps[i] = steps4[i];
  }
  g->ops.push_back(std::move(op));
}

void xdnac_graph_add_pool(
    XdnacGraphRunner* g, int32_t is_avg, int32_t in_id, int32_t out_id,
    int32_t kh, int32_t kw, int32_t sh, int32_t sw,
    int32_t pt, int32_t pl, int32_t pb, int32_t pr,
    int32_t mult, int32_t shift, int32_t qmin, int32_t qmax) {
  GraphOp op;
  op.kind = is_avg ? OP_AVGPOOL : OP_MAXPOOL;
  op.in_ids = {in_id};
  op.out_id = out_id;
  op.kh = kh; op.kw = kw; op.sh = sh; op.sw = sw;
  op.pt = pt; op.pl = pl; op.pb = pb; op.pr = pr;
  op.m0 = mult; op.s0 = shift;
  op.qmin = qmin; op.qmax = qmax;
  g->ops.push_back(std::move(op));
}

void xdnac_graph_add_upsample(
    XdnacGraphRunner* g, int32_t in_id, int32_t out_id, int32_t scale_h, int32_t scale_w) {
  GraphOp op;
  op.kind = OP_UPSAMPLE;
  op.in_ids = {in_id};
  op.out_id = out_id;
  op.scale_h = scale_h;
  op.scale_w = scale_w;
  g->ops.push_back(std::move(op));
}

// ---- [xopt] API ------------------------------------------------------------------------------------------------
int xdnac_graph_alloc_act(XdnacGraphRunner* g, size_t act_bytes, size_t arena_bytes) {
  g->act_bytes = std::max<size_t>(4096, align64(act_bytes));
  g->act_bo = xdnac_alloc_bo(g->dev, g->act_bytes);
  if (!g->act_bo) return -1;
  g->act_ptr = reinterpret_cast<uint8_t*>(xdnac_bo_ptr(g->act_bo));
  memset(g->act_ptr, 0, g->act_bytes);
  xdnac_bo_sync_h2d(g->act_bo, 0, g->act_bytes);
  g->act_arena.assign(arena_bytes + 64, 0);
  return 0;
}

void xdnac_graph_set_tensor_layout(XdnacGraphRunner* g, int32_t tid, size_t p00_off, int32_t rw, int32_t ps,
                                   const int32_t* pieces, int32_t n_pieces) {
  TensorInfo& t = g->tensors[tid];
  t.kind = 1; t.p00_off = p00_off; t.rw = rw; t.ps = ps;
  t.pieces.assign(pieces, pieces + 2 * n_pieces);
}

// Split layout (kind 2): even rows at p00_off, odd rows at p_odd_off, row pitch rw pixels for every second row.
void xdnac_graph_set_tensor_split(XdnacGraphRunner* g, int32_t tid, size_t p_odd_off) {
  TensorInfo& t = g->tensors[tid];
  t.kind = 2; t.p_odd_off = p_odd_off;
}

// Quantize a float NHWC image straight into the (dense) input tensor: q = clip(rint(x / scale)), double precision
// like the reference (numpy round = round half to even).
void xdnac_graph_set_input_f32(XdnacGraphRunner* g, int32_t tid, const float* src, double scale, int32_t qmin, int32_t qmax) {
  const TensorInfo& t = g->tensors[tid];
  int16_t* dst = reinterpret_cast<int16_t*>(g->act_arena.data() + t.arena_offset);
  const size_t n = static_cast<size_t>(t.h) * t.w * t.c, n4 = n & ~static_cast<size_t>(3);
  const __m256d vs = _mm256_set1_pd(scale), vlo = _mm256_set1_pd(qmin), vhi = _mm256_set1_pd(qmax);
  #pragma omp parallel for schedule(static) if(n >= 65536)
  for (size_t i = 0; i < n4; i += 4) {
    __m256d v = _mm256_div_pd(_mm256_cvtps_pd(_mm_loadu_ps(src + i)), vs);
    v = _mm256_round_pd(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i q = _mm256_cvtpd_epi32(_mm256_min_pd(_mm256_max_pd(v, vlo), vhi));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i), _mm_packs_epi32(q, q));
  }
  for (size_t i = n4; i < n; ++i) {
    double v = __builtin_nearbyint(static_cast<double>(src[i]) / scale);
    dst[i] = static_cast<int16_t>(v < qmin ? qmin : (v > qmax ? qmax : v));
  }
}

// De-quantized NCHW float copy of a tensor (graph output for the CPU tail): dst[c][y][x] = float(q) * scale.
void xdnac_graph_read_output_nchw_f32(XdnacGraphRunner* g, int32_t tid, float* dst, float scale) {
  const TensorInfo& t = g->tensors[tid];
  xo_flush_t(g, tid);
  const size_t HW = static_cast<size_t>(t.h) * t.w;
  std::vector<int32_t> pcs = t.pieces;
  if (t.kind == 0) pcs = {0, t.c};
  for (int32_t y = 0; y < t.h; ++y) {
    const int16_t* srow = (t.kind == 0)
        ? reinterpret_cast<const int16_t*>(g->act_arena.data() + t.arena_offset) + static_cast<size_t>(y) * t.w * t.c
        : xo_rowp(g, t, y);
    const int32_t ps = (t.kind == 0) ? t.c : t.ps;
    float* d = dst + static_cast<size_t>(y) * t.w;
    for (int32_t x = 0; x < t.w; ++x) {
      const int16_t* sp = srow + static_cast<size_t>(x) * ps;
      size_t ch = 0;
      for (size_t k = 0; k + 1 < pcs.size(); k += 2)
        for (int32_t n = 0; n < pcs[k + 1]; ++n, ++ch) d[ch * HW + x] = static_cast<float>(sp[pcs[k] + n]) * scale;
    }
  }
}

// ---- [xopt] YOLOv8/v9 detection head (the model's CPU tail) without ONNX Runtime ---------------------------------
// The tail is: per anchor (pixel of one of the output maps) 4 x reg DFL bins -> softmax -> expectation (weights w)
// = distances l, t, r, b -> box (cx, cy, w, h) * stride; nc class logits -> sigmoid. Output [4 + nc][anchors], the
// anchors in the order of the maps, row-major. The inputs are int16 with a per-map scale, so exp and sigmoid are
// table look-ups: exp(v_i - v_max) = lut_exp[q_max - q_i], sigmoid = lut_sig[q].
int xdnac_graph_yolo_setup(XdnacGraphRunner* g, int32_t n_maps, const int32_t* tids, const float* scales, int32_t reg,
                           int32_t nc, const float* dfl_w, const float* anchors, const float* strides) {
  auto Y = std::make_unique<XoYolo>();
  Y->reg = reg; Y->nc = nc;
  for (int32_t k = 0; k < n_maps; ++k) {
    const TensorInfo& t = g->tensors[tids[k]];
    if (t.c != 4 * reg + nc) return -1;
    XoYoloMap M;
    M.tid = tids[k];
    if (t.kind == 0) {
      for (int32_t c = 0; c < t.c; ++c) M.off.push_back(c);
    } else {
      for (size_t i = 0; i + 1 < t.pieces.size(); i += 2)
        for (int32_t c = 0; c < t.pieces[i + 1]; ++c) M.off.push_back(t.pieces[i] + c);
    }
    if (static_cast<int32_t>(M.off.size()) != t.c) return -1;
    const float sc = scales[k];
    M.lut_exp.resize(65536); M.lut_sig.resize(65536);
    for (int32_t i = 0; i < 65536; ++i) {
      const float xe = static_cast<float>(i) * sc, xs = static_cast<float>(i - 32768) * sc;
      M.lut_exp[i] = static_cast<float>(__builtin_exp(-static_cast<double>(xe)));
      M.lut_sig[i] = static_cast<float>(1.0 / (1.0 + __builtin_exp(-static_cast<double>(xs))));
    }
    Y->n += static_cast<size_t>(t.h) * t.w;
    Y->maps.push_back(std::move(M));
  }
  Y->w.assign(dfl_w, dfl_w + reg);
  Y->anchors.assign(anchors, anchors + 2 * Y->n);
  Y->strides.assign(strides, strides + Y->n);
  g->yolo = std::move(Y);
  return 0;
}

void xdnac_graph_yolo_run(XdnacGraphRunner* g, float* out) {
  const XoYolo& Y = *g->yolo;
  const int32_t R = Y.reg, NC = Y.nc;
  const size_t N = Y.n;
  size_t a_base = 0;
  for (const XoYoloMap& M : Y.maps) {
    const TensorInfo& t = g->tensors[M.tid];
    xo_flush_t(g, M.tid);
    const int32_t ps = (t.kind == 0) ? t.c : t.ps;
    const float* le = M.lut_exp.data();
    const float* ls = M.lut_sig.data() + 32768;
    const int32_t* off = M.off.data();
    bool contig = (R == 16);                 // the 16 bins of every side are neighbours in memory
    for (int32_t i = 0; i < 4 * R && contig; ++i) contig = (off[i] == off[i - i % R] + i % R);
    #pragma omp parallel for schedule(static) if(static_cast<size_t>(t.h) * t.w >= 1024)
    for (int32_t y = 0; y < t.h; ++y) {
      const int16_t* rec = (t.kind == 0)
          ? reinterpret_cast<const int16_t*>(g->act_arena.data() + t.arena_offset) + static_cast<size_t>(y) * t.w * t.c
          : xo_rowp(g, t, y);
      const size_t a0 = a_base + static_cast<size_t>(y) * t.w;
      for (int32_t x = 0; x < t.w; ++x) {
        const int16_t* p = rec + static_cast<size_t>(x) * ps;
        float d[4];
        for (int32_t sd = 0; sd < 4; ++sd) {
          if (contig) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + off[sd * 16]));
            const __m128i v0 = _mm256_castsi256_si128(v), v1 = _mm256_extracti128_si256(v, 1);
            __m128i m = _mm_max_epi16(v0, v1);
            m = _mm_max_epi16(m, _mm_shuffle_epi32(m, 0x4E));
            m = _mm_max_epi16(m, _mm_shuffle_epi32(m, 0xB1));
            m = _mm_max_epi16(m, _mm_shufflelo_epi16(m, 0xB1));
            const __m256i vm = _mm256_set1_epi32(static_cast<int16_t>(_mm_extract_epi16(m, 0)));
            const __m256 e0 = _mm256_i32gather_ps(le, _mm256_sub_epi32(vm, _mm256_cvtepi16_epi32(v0)), 4);
            const __m256 e1 = _mm256_i32gather_ps(le, _mm256_sub_epi32(vm, _mm256_cvtepi16_epi32(v1)), 4);
            __m256 sm = _mm256_add_ps(e0, e1);
            __m128 h = _mm_add_ps(_mm256_castps256_ps128(sm), _mm256_extractf128_ps(sm, 1));
            h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
            const __m256 vs = _mm256_set1_ps(_mm_cvtss_f32(h));
            sm = _mm256_add_ps(_mm256_mul_ps(_mm256_div_ps(e0, vs), _mm256_loadu_ps(Y.w.data())),
                               _mm256_mul_ps(_mm256_div_ps(e1, vs), _mm256_loadu_ps(Y.w.data() + 8)));
            h = _mm_add_ps(_mm256_castps256_ps128(sm), _mm256_extractf128_ps(sm, 1));
            h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
            d[sd] = _mm_cvtss_f32(h);
          } else {
            int32_t mx = -32768;
            for (int32_t i = 0; i < R; ++i) mx = std::max<int32_t>(mx, p[off[sd * R + i]]);
            float se = 0.0f, acc = 0.0f;
            for (int32_t i = 0; i < R; ++i) se += le[mx - p[off[sd * R + i]]];
            for (int32_t i = 0; i < R; ++i) acc += (le[mx - p[off[sd * R + i]]] / se) * Y.w[i];
            d[sd] = acc;
          }
        }
        const size_t a = a0 + x;
        const float ax = Y.anchors[a], ay = Y.anchors[N + a], st = Y.strides[a];
        const float x1 = ax - d[0], y1 = ay - d[1], x2 = ax + d[2], y2 = ay + d[3];
        out[a] = ((x1 + x2) / 2.0f) * st;
        out[N + a] = ((y1 + y2) / 2.0f) * st;
        out[2 * N + a] = (x2 - x1) * st;
        out[3 * N + a] = (y2 - y1) * st;
      }
      for (int32_t c = 0; c < NC; ++c) {      // class scores, channel-major (the row's records stay in the cache)
        const int16_t* p = rec + off[4 * R + c];
        float* dst = out + (4 + static_cast<size_t>(c)) * N + a0;
        for (int32_t x = 0; x < t.w; ++x) dst[x] = ls[p[static_cast<size_t>(x) * ps]];
      }
    }
    a_base += static_cast<size_t>(t.h) * t.w;
  }
}

// Device address of the buffers the control code refers to (0, 2 = activations, 1 = weights).
uint64_t xdnac_graph_bo_addr(XdnacGraphRunner* g, int32_t arg) {
  return xdnac_bo_paddr(arg == 1 ? g->wt_bo : g->act_bo);
}

// Segment control code without address-patch ops: the shim BDs carry absolute addresses, written here once at load
// time. rel = triples (word index of the BD's address word in the segment, argument index, byte offset).
void xdnac_graph_seg_reloc(XdnacGraphRunner* g, size_t txn_byte_off, const int64_t* rel, int32_t n) {
  uint32_t* w = reinterpret_cast<uint32_t*>(g->txns_blob.data() + txn_byte_off);
  const uint64_t base[3] = {xdnac_bo_paddr(g->act_bo), xdnac_bo_paddr(g->wt_bo), xdnac_bo_paddr(g->act_bo)};
  for (int32_t i = 0; i < n; ++i) {
    // the firmware's address patch adds 2 GB (DDR offset in the AIE address map) to "argument + offset"
    const uint64_t a = base[rel[3 * i + 1]] + static_cast<uint64_t>(rel[3 * i + 2]) + 0x80000000ull;
    uint32_t* p = w + rel[3 * i];
    p[0] = static_cast<uint32_t>(a & 0xFFFFFFFCull);
    p[1] = (p[1] & 0xFFFF0000u) | static_cast<uint32_t>((a >> 32) & 0xFFFFu);
  }
}

int xdnac_graph_add_seg(XdnacGraphRunner* g, size_t txn_byte_off, uint32_t txn_words, int32_t n_tiles) {
  GraphOp op;
  op.kind = OP_SEG;
  op.out_id = -1;
  op.seg_tiles = n_tiles;
  const uint32_t* txn_ptr = reinterpret_cast<const uint32_t*>(g->txns_blob.data() + txn_byte_off);
  XdnacBuffer* bos[3] = {g->act_bo, g->wt_bo, g->act_bo};
  uint64_t offs[3] = {0, 0, 0};
  op.seg_cmd = xdnac_prepare_txn(g->dev, txn_ptr, txn_words, bos, offs, 3);
  if (!op.seg_cmd) return -1;
  g->ops.push_back(std::move(op));
  return 0;
}

void xdnac_graph_add_stem(XdnacGraphRunner* g, int32_t in_id, int32_t pv, const int64_t* passes, int32_t n_pass) {
  GraphOp op;
  op.kind = OP_STEM;
  op.in_ids = {in_id};
  op.out_id = -1;
  op.stem_pv = pv;
  op.stem_pass.assign(passes, passes + 5 * static_cast<size_t>(n_pass));
  g->ops.push_back(std::move(op));
}

void xdnac_graph_add_copy(XdnacGraphRunner* g, int32_t in_id, int32_t out_id, int32_t ch_off) {
  GraphOp op;
  op.kind = OP_COPY;
  op.in_ids = {in_id};
  op.out_id = out_id;
  op.copy_ch = ch_off;
  g->ops.push_back(std::move(op));
}

// Dense NHWC copy of any tensor (after execute).
void xdnac_graph_read_tensor(XdnacGraphRunner* g, int32_t tid, int16_t* dst) {
  xo_gather(g, tid);
  const TensorInfo& t = g->tensors[tid];
  memcpy(dst, g->act_arena.data() + t.arena_offset, static_cast<size_t>(t.h) * t.w * t.c * sizeof(int16_t));
}

void* xdnac_graph_tensor_ptr(XdnacGraphRunner* g, int32_t tensor_id) {
  return g->act_arena.data() + g->tensors[tensor_id].arena_offset;
}

int xdnac_graph_execute(XdnacGraphRunner* g, XdnacGraphStats* out_stats) {
  using clk = std::chrono::steady_clock;
  auto ms_since = [](clk::time_point a, clk::time_point b) -> double {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };

  auto t_start = clk::now();
  double npu_ms = 0.0, sync_ms = 0.0, pack_ms = 0.0, epi_ms = 0.0, other_ms = 0.0;
  int32_t chunks_run = 0, tiles_run = 0;

  const int32_t M_t = g->M_t, N_t = g->N_t;
  const size_t tile_c_elems = g->tile_c_elems;
  int16_t* const tile_a_ptr = g->tile_a_ptr;
  const int16_t* const tile_c_i16_ptr = g->tile_c_i16_ptr;

  std::vector<double>& prof = g->prof;
  if (prof.size() != g->ops.size() * 4) prof.assign(g->ops.size() * 4, 0.0);
  for (const auto& op : g->ops) {
    const size_t op_i = static_cast<size_t>(&op - g->ops.data());
    if (op.kind == OP_SEG) {
      auto tn0 = clk::now();
      int rc = xdnac_run_txn(g->dev, op.seg_cmd, 10000);
      if (rc != 0) return rc;
      double d_ = ms_since(tn0, clk::now());
      npu_ms += d_; prof[op_i * 4 + 2] += d_;
      chunks_run += 1;
      tiles_run += op.seg_tiles;
      continue;
    }
    if (op.kind == OP_STEM) {
      auto tp0 = clk::now();
      xo_stem(g, op);
      double d_ = ms_since(tp0, clk::now());
      pack_ms += d_; prof[op_i * 4 + 0] += d_;
      continue;
    }
    if (op.kind != OP_CONV2D && op.kind != OP_CONCAT) {
      static const int no_fast = env_on("XO_NOFAST") ? 1 : 0;
      auto to0 = clk::now();
      bool done = false;
      if (no_fast) done = false;
      else if (op.kind == OP_ADD) done = xo_add_fast(g, op);
      else if (op.kind == OP_AVGPOOL || op.kind == OP_MAXPOOL) done = xo_pool_fast(g, op);
      else done = xo_move_fast(g, op);
      if (done) {
        double d_ = ms_since(to0, clk::now());
        other_ms += d_; prof[op_i * 4 + 3] += d_;
        continue;
      }
    }
    {
      auto tg0 = clk::now();
      for (int32_t id : op.in_ids) xo_gather(g, id);
      double d_ = ms_since(tg0, clk::now());
      if (op.kind == OP_CONV2D) { pack_ms += d_; prof[op_i * 4 + 0] += d_; }
      else { other_ms += d_; prof[op_i * 4 + 3] += d_; }
    }
    if (op.kind == OP_COPY) {
      auto to0 = clk::now();
      const TensorInfo& it = g->tensors[op.in_ids[0]];
      xo_scatter(g, op.out_id, reinterpret_cast<const int16_t*>(g->act_arena.data() + it.arena_offset), it.c, op.copy_ch);
      double d_ = ms_since(to0, clk::now());
      other_ms += d_; prof[op_i * 4 + 3] += d_;
      continue;
    }
    if (op.kind == OP_CONV2D) {
      const int16_t* in_ptr = reinterpret_cast<const int16_t*>(
          g->act_arena.data() + g->tensors[op.in_ids[0]].arena_offset);
      int16_t* out_ptr = reinterpret_cast<int16_t*>(
          g->act_arena.data() + g->tensors[op.out_id].arena_offset);

      const int32_t M = op.oh * op.ow;
      const int32_t ci_g = op.ci / op.groups;
      const int32_t co_g = op.co / op.groups;

      // 1. Prepare input BO ONCE per layer (shared across all chunks & N-tiles!)
      auto tp0 = clk::now();
      size_t sync_a_bytes = 0;

      if (op.input_mode == INPUT_MODE_DMA_3X3) {
        // Virtual ShimDMA im2col: only pad 1-pixel border around [H, W, c_pad_dma]
        const int32_t wp = op.iw + 2;
        const int32_t c_pad = op.c_pad_dma;
        const size_t row_elems = static_cast<size_t>(wp) * c_pad;
        // Top & bottom border rows
        memset(tile_a_ptr, 0, row_elems * sizeof(int16_t));
        memset(tile_a_ptr + static_cast<size_t>(op.ih + 1) * row_elems, 0, row_elems * sizeof(int16_t));

        if (op.ci == c_pad) {
          const size_t active_row_bytes = static_cast<size_t>(op.iw) * op.ci * sizeof(int16_t);
          const size_t px_bytes = static_cast<size_t>(c_pad) * sizeof(int16_t);
          #pragma omp parallel for schedule(static) if(op.ih >= 16)
          for (int32_t y = 0; y < op.ih; ++y) {
            int16_t* drow = tile_a_ptr + static_cast<size_t>(y + 1) * row_elems;
            memset(drow, 0, px_bytes);
            memcpy(drow + c_pad, in_ptr + static_cast<size_t>(y) * op.iw * op.ci, active_row_bytes);
            memset(drow + static_cast<size_t>(op.iw + 1) * c_pad, 0, px_bytes);
          }
        } else {
          const size_t ci_bytes = static_cast<size_t>(op.ci) * sizeof(int16_t);
          const size_t px_bytes = static_cast<size_t>(c_pad) * sizeof(int16_t);
          #pragma omp parallel for schedule(static) if(op.ih >= 8)
          for (int32_t y = 0; y < op.ih; ++y) {
            int16_t* drow = tile_a_ptr + static_cast<size_t>(y + 1) * row_elems;
            const int16_t* srow = in_ptr + static_cast<size_t>(y) * op.iw * op.ci;
            memset(drow, 0, px_bytes);
            for (int32_t x = 0; x < op.iw; ++x) {
              memcpy(drow + static_cast<size_t>(x + 1) * c_pad, srow + static_cast<size_t>(x) * op.ci, ci_bytes);
            }
            memset(drow + static_cast<size_t>(op.iw + 1) * c_pad, 0, px_bytes);
          }
        }
        sync_a_bytes = align64(static_cast<size_t>(op.ih + 2) * row_elems * sizeof(int16_t));
        if (sync_a_bytes > op.a_bo_bytes) sync_a_bytes = op.a_bo_bytes;

      } else if (op.input_mode == INPUT_MODE_DMA_1X1) {
        // Direct unpadded [M, C_in] copy — ZERO im2col!
        const size_t in_bytes = static_cast<size_t>(M) * op.ci * sizeof(int16_t);
        memcpy(tile_a_ptr, in_ptr, in_bytes);
        sync_a_bytes = align64(in_bytes);
        if (sync_a_bytes > op.a_bo_bytes) sync_a_bytes = op.a_bo_bytes;

      } else {
        // INPUT_MODE_PACKED_FULLK: full-K packed [gr, m_tiles, M_t, K_pad]
        const int32_t K_pad = op.c_pad_dma;
        const int32_t m_tiles = (M + M_t - 1) / M_t;
        const size_t tile_elems = static_cast<size_t>(M_t) * K_pad;
        const bool is_1x1_fast = (op.kh == 1 && op.kw == 1 && op.sh == 1 && op.sw == 1 &&
                                  op.pt == 0 && op.pl == 0 && op.pb == 0 && op.pr == 0);
        const size_t ci_g_bytes = static_cast<size_t>(ci_g) * sizeof(int16_t);

        for (int32_t g_idx = 0; g_idx < op.groups; ++g_idx) {
          const int32_t g_c_off = g_idx * ci_g;
          int16_t* g_dst_base = tile_a_ptr + static_cast<size_t>(g_idx) * m_tiles * tile_elems;
          if (is_1x1_fast) {
            #pragma omp parallel for schedule(static) if(M >= 256)
            for (int32_t m = 0; m < M; ++m) {
              const int32_t mt = m / M_t;
              const int32_t r = m - mt * M_t;
              memcpy(g_dst_base + static_cast<size_t>(mt) * tile_elems + static_cast<size_t>(r) * K_pad,
                     in_ptr + static_cast<size_t>(m) * op.ci + g_c_off,
                     ci_g_bytes);
            }
          } else {
            #pragma omp parallel for schedule(static) if(M >= 64)
            for (int32_t m = 0; m < M; ++m) {
              const int32_t mt = m / M_t;
              const int32_t r = m - mt * M_t;
              const int32_t oy = m / op.ow;
              const int32_t ox = m - oy * op.ow;
              const int32_t iy0 = oy * op.sh - op.pt;
              const int32_t ix0 = ox * op.sw - op.pl;
              int16_t* dst_row = g_dst_base + static_cast<size_t>(mt) * tile_elems + static_cast<size_t>(r) * K_pad;
              int32_t tap_off = 0;
              for (int32_t ky = 0; ky < op.kh; ++ky) {
                const int32_t iy = iy0 + ky;
                const bool y_ok = (static_cast<uint32_t>(iy) < static_cast<uint32_t>(op.ih));
                for (int32_t kx = 0; kx < op.kw; ++kx) {
                  const int32_t ix = ix0 + kx;
                  if (y_ok && static_cast<uint32_t>(ix) < static_cast<uint32_t>(op.iw)) {
                    const int16_t* src = in_ptr + (static_cast<size_t>(iy) * op.iw + ix) * op.ci + g_c_off;
                    memcpy(dst_row + tap_off, src, ci_g_bytes);
                  } else {
                    memset(dst_row + tap_off, 0, ci_g_bytes);
                  }
                  tap_off += ci_g;
                }
              }
            }
          }
        }
        sync_a_bytes = align64(static_cast<size_t>(op.groups) * m_tiles * tile_elems * sizeof(int16_t));
        if (sync_a_bytes > op.a_bo_bytes) sync_a_bytes = op.a_bo_bytes;
      }

      auto tp1 = clk::now();
      pack_ms += ms_since(tp0, tp1); prof[op_i * 4 + 0] += ms_since(tp0, tp1);

      // 2. Sync input BO H2D ONCE per layer!
      if (sync_a_bytes > 0) {
        xdnac_bo_sync_h2d(g->tile_a_bo, 0, sync_a_bytes);
      }
      auto ts1 = clk::now();
      sync_ms += ms_since(tp1, ts1); prof[op_i * 4 + 1] += ms_since(tp1, ts1);

      // 3. Execute all ERT TXN chunks for this layer
      const int32_t wp = op.iw + 2;
      const int32_t mp = op.ih * wp;

      for (const auto& ch : op.chunks) {
        auto tn0 = clk::now();
        int rc = xdnac_run_txn(g->dev, ch.cmd, 10000);
        if (rc != 0) return rc;
        auto tn1 = clk::now();
        npu_ms += ms_since(tn0, tn1); prof[op_i * 4 + 2] += ms_since(tn0, tn1);
        chunks_run += 1;
        tiles_run += ch.num_c_slots;

        // 4. Sync ONLY final int16 outputs D2H
        size_t c_bytes = static_cast<size_t>(ch.num_c_slots) * tile_c_elems * sizeof(int16_t);
        xdnac_bo_sync_d2h(g->tile_c_bo, 0, c_bytes);
        auto ts2 = clk::now();
        sync_ms += ms_since(tn1, ts2); prof[op_i * 4 + 1] += ms_since(tn1, ts2);

        // 5. ZERO CPU MATH! Pure contiguous int16 unpack into act_arena
        const int32_t n_u = static_cast<int32_t>(ch.units.size());
        if (op.input_mode == INPUT_MODE_DMA_3X3) {
          #pragma omp parallel for schedule(static) if(n_u >= 4)
          for (int32_t ui = 0; ui < n_u; ++ui) {
            const auto& u = ch.units[ui];
            const int32_t j0 = u.row_or_j0;
            const int32_t n0 = u.nt_i * N_t;
            const int32_t n_valid = std::min(N_t, op.co - n0);
            const int16_t* src_base = tile_c_i16_ptr + static_cast<size_t>(u.c_slot) * tile_c_elems;
            const int32_t r_end = std::min(M_t, mp - j0);
            int32_t r = 0;
            while (r < r_end) {
              const int32_t j = j0 + r;
              const int32_t oy = j / wp;
              const int32_t ox = j - oy * wp;
              if (ox >= op.ow) {
                r += (wp - ox);
                continue;
              }
              const int32_t run = std::min(op.ow - ox, r_end - r);
              if (op.co == N_t && n_valid == N_t) {
                memcpy(out_ptr + (static_cast<size_t>(oy) * op.ow + ox) * op.co,
                       src_base + static_cast<size_t>(r) * N_t,
                       static_cast<size_t>(run) * N_t * sizeof(int16_t));
              } else {
                const size_t n_bytes = static_cast<size_t>(n_valid) * sizeof(int16_t);
                int16_t* drow = out_ptr + (static_cast<size_t>(oy) * op.ow + ox) * op.co + n0;
                const int16_t* srow = src_base + static_cast<size_t>(r) * N_t;
                for (int32_t k = 0; k < run; ++k) {
                  memcpy(drow + static_cast<size_t>(k) * op.co, srow + static_cast<size_t>(k) * N_t, n_bytes);
                }
              }
              r += run;
            }
          }
        } else {
          #pragma omp parallel for schedule(static) if(n_u >= 4)
          for (int32_t ui = 0; ui < n_u; ++ui) {
            const auto& u = ch.units[ui];
            const int32_t m0 = u.row_or_j0;
            const int32_t m_valid = std::min(M_t, M - m0);
            const int32_t n0 = u.nt_i * N_t;
            const int32_t n_valid = std::min(N_t, co_g - n0);
            const int32_t g_o_off = u.g_idx * co_g + n0;
            const int16_t* src_base = tile_c_i16_ptr + static_cast<size_t>(u.c_slot) * tile_c_elems;
            if (op.groups == 1 && op.co == N_t && n_valid == N_t) {
              memcpy(out_ptr + static_cast<size_t>(m0) * op.co, src_base,
                     static_cast<size_t>(m_valid) * N_t * sizeof(int16_t));
            } else {
              const size_t n_bytes = static_cast<size_t>(n_valid) * sizeof(int16_t);
              for (int32_t r = 0; r < m_valid; ++r) {
                memcpy(out_ptr + static_cast<size_t>(m0 + r) * op.co + g_o_off,
                       src_base + static_cast<size_t>(r) * N_t,
                       n_bytes);
              }
            }
          }
        }
        auto te1 = clk::now();
        epi_ms += ms_since(ts2, te1); prof[op_i * 4 + 3] += ms_since(ts2, te1);
      }
      {
        auto tc0 = clk::now();
        xo_scatter(g, op.out_id, out_ptr, op.co, 0);
        double d_ = ms_since(tc0, clk::now());
        epi_ms += d_; prof[op_i * 4 + 3] += d_;
      }
    } else {
      auto to0 = clk::now();
      const auto& out_t = g->tensors[op.out_id];
      int16_t* out_ptr = reinterpret_cast<int16_t*>(g->act_arena.data() + out_t.arena_offset);

      if (op.kind == OP_ADD) {
        const int16_t* a = reinterpret_cast<const int16_t*>(g->act_arena.data() + g->tensors[op.in_ids[0]].arena_offset);
        const int16_t* b = reinterpret_cast<const int16_t*>(g->act_arena.data() + g->tensors[op.in_ids[1]].arena_offset);
        const size_t total = static_cast<size_t>(out_t.h) * out_t.w * out_t.c;
        #pragma omp parallel for schedule(static) if(total >= 16384)
        for (size_t i = 0; i < total; ++i) {
          int32_t ra = aie2_srs_mul_shift(a[i], op.m0, op.s0);
          int32_t rb = aie2_srs_mul_shift(b[i], op.m1, op.s1);
          out_ptr[i] = clamp_i16(ra + rb, op.qmin, op.qmax);
        }
      } else if (op.kind == OP_CONCAT) {
        const size_t HW = static_cast<size_t>(out_t.h) * out_t.w;
        const int32_t C_out = out_t.c;
        int32_t c_off = 0;
        for (size_t idx = 0; idx < op.in_ids.size(); ++idx) {
          const auto& it = g->tensors[op.in_ids[idx]];
          const int16_t* src = reinterpret_cast<const int16_t*>(g->act_arena.data() + it.arena_offset);
          const int32_t ci = it.c;
          const bool same = (op.same_scale[idx] != 0);
          const int32_t m_i = op.mults[idx];
          const int32_t s_i = op.shifts[idx];
          #pragma omp parallel for schedule(static) if(HW * ci >= 16384)
          for (size_t px = 0; px < HW; ++px) {
            const int16_t* srow = src + px * ci;
            int16_t* drow = out_ptr + px * C_out + c_off;
            if (same) {
              memcpy(drow, srow, static_cast<size_t>(ci) * sizeof(int16_t));
            } else {
              for (int32_t c = 0; c < ci; ++c) {
                drow[c] = clamp_i16(aie2_srs_mul_shift(srow[c], m_i, s_i), op.qmin, op.qmax);
              }
            }
          }
          c_off += ci;
        }
      } else if (op.kind == OP_SLICE) {
        const auto& it = g->tensors[op.in_ids[0]];
        const int16_t* src = reinterpret_cast<const int16_t*>(g->act_arena.data() + it.arena_offset);
        const int32_t h0 = op.sl_starts[1], hs = op.sl_steps[1];
        const int32_t w0 = op.sl_starts[2], ws = op.sl_steps[2];
        const int32_t c0 = op.sl_starts[3], cs = op.sl_steps[3];
        for (int32_t y = 0; y < out_t.h; ++y) {
          int32_t sy = h0 + y * hs;
          for (int32_t x = 0; x < out_t.w; ++x) {
            int32_t sx = w0 + x * ws;
            const int16_t* srow = src + (static_cast<size_t>(sy) * it.w + sx) * it.c + c0;
            int16_t* drow = out_ptr + (static_cast<size_t>(y) * out_t.w + x) * out_t.c;
            if (cs == 1) {
              memcpy(drow, srow, static_cast<size_t>(out_t.c) * sizeof(int16_t));
            } else {
              for (int32_t c = 0; c < out_t.c; ++c) drow[c] = srow[c * cs];
            }
          }
        }
      } else if (op.kind == OP_MAXPOOL || op.kind == OP_AVGPOOL) {
        const auto& it = g->tensors[op.in_ids[0]];
        const int16_t* src = reinterpret_cast<const int16_t*>(g->act_arena.data() + it.arena_offset);
        const int32_t C = out_t.c;
        #pragma omp parallel for schedule(static) if(out_t.h >= 8)
        for (int32_t oy = 0; oy < out_t.h; ++oy) {
          for (int32_t ox = 0; ox < out_t.w; ++ox) {
            int16_t* drow = out_ptr + (static_cast<size_t>(oy) * out_t.w + ox) * C;
            if (op.kind == OP_MAXPOOL) {
              for (int32_t c = 0; c < C; ++c) drow[c] = -32768;
              for (int32_t ky = 0; ky < op.kh; ++ky) {
                int32_t iy = oy * op.sh - op.pt + ky;
                if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(it.h)) continue;
                for (int32_t kx = 0; kx < op.kw; ++kx) {
                  int32_t ix = ox * op.sw - op.pl + kx;
                  if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(it.w)) continue;
                  const int16_t* srow = src + (static_cast<size_t>(iy) * it.w + ix) * C;
                  for (int32_t c = 0; c < C; ++c) {
                    if (srow[c] > drow[c]) drow[c] = srow[c];
                  }
                }
              }
            } else {
              std::vector<int32_t> acc(C, 0);
              for (int32_t ky = 0; ky < op.kh; ++ky) {
                int32_t iy = oy * op.sh - op.pt + ky;
                if (static_cast<uint32_t>(iy) >= static_cast<uint32_t>(it.h)) continue;
                for (int32_t kx = 0; kx < op.kw; ++kx) {
                  int32_t ix = ox * op.sw - op.pl + kx;
                  if (static_cast<uint32_t>(ix) >= static_cast<uint32_t>(it.w)) continue;
                  const int16_t* srow = src + (static_cast<size_t>(iy) * it.w + ix) * C;
                  for (int32_t c = 0; c < C; ++c) acc[c] += srow[c];
                }
              }
              for (int32_t c = 0; c < C; ++c) {
                drow[c] = clamp_i16(aie2_srs_mul_shift(acc[c], op.m0, op.s0), op.qmin, op.qmax);
              }
            }
          }
        }
      } else if (op.kind == OP_UPSAMPLE) {
        const auto& it = g->tensors[op.in_ids[0]];
        const int16_t* src = reinterpret_cast<const int16_t*>(g->act_arena.data() + it.arena_offset);
        const int32_t C = out_t.c;
        for (int32_t oy = 0; oy < out_t.h; ++oy) {
          int32_t iy = oy / op.scale_h;
          for (int32_t ox = 0; ox < out_t.w; ++ox) {
            int32_t ix = ox / op.scale_w;
            memcpy(
                out_ptr + (static_cast<size_t>(oy) * out_t.w + ox) * C,
                src + (static_cast<size_t>(iy) * it.w + ix) * C,
                static_cast<size_t>(C) * sizeof(int16_t));
          }
        }
      }
      xo_scatter(g, op.out_id, out_ptr, out_t.c, 0);
      { double d_ = ms_since(to0, clk::now()); other_ms += d_; prof[op_i * 4 + 3] += d_; }
    }
  }

  auto t_end = clk::now();
  if (out_stats) {
    out_stats->total_ms = ms_since(t_start, t_end);
    out_stats->npu_ioctl_ms = npu_ms;
    out_stats->bo_sync_ms = sync_ms;
    out_stats->pack_im2col_ms = pack_ms;
    out_stats->epilogue_ms = epi_ms;
    out_stats->other_ops_ms = other_ms;
    out_stats->ert_chunks_run = chunks_run;
    out_stats->npu_tiles_run = tiles_run;
  }
  return 0;
}

int xdnac_graph_op_prof(XdnacGraphRunner* g, double* out, int max_vals) {
  int n = static_cast<int>(g->prof.size());
  if (n > max_vals) n = max_vals;
  for (int i = 0; i < n; ++i) out[i] = g->prof[i];
  return static_cast<int>(g->prof.size());
}

void xdnac_graph_op_prof_reset(XdnacGraphRunner* g) { std::fill(g->prof.begin(), g->prof.end(), 0.0); }

}  // extern "C"
