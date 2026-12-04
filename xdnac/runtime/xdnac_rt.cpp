// SPDX-License-Identifier: Apache-2.0
// xdnac_rt.cpp — Standalone Zero-Copy Direct-ioctl AMD XDNA1 (npu1_4col) Runtime
// Compiles into libxdnac_rt.so with ZERO IREE runtime dependencies (links only shim_xdna).
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "bo.h"
#include "device.h"
#include "ert.h"
#include "hwctx.h"
#include "hwq.h"
#include "kernel.h"
#include "xrt_mem.h"

using namespace shim_xdna;

struct XdnacDevice {
  std::unique_ptr<device> dev;
  std::unique_ptr<hw_ctx> ctx;
  cuidx_t cu_idx{};
  hw_q* hwq = nullptr;
};

struct XdnacBuffer {
  std::unique_ptr<bo> b;
  void* mapped = nullptr;
  size_t size = 0;
};

struct XdnacTxnCmd {
  std::unique_ptr<bo> inst_bo;
  std::unique_ptr<kernel> cmd;
  uint32_t num_words = 0;
};

extern "C" {

XdnacDevice* xdnac_open(const char* pdi_path, const char* cu_name, uint32_t n_rows, uint32_t n_cols) {
  std::ifstream f(pdi_path, std::ios::binary | std::ios::ate);
  if (!f) {
    fprintf(stderr, "[xdnac_rt] Failed to open PDI: %s\n", pdi_path);
    return nullptr;
  }
  size_t sz = static_cast<size_t>(f.tellg());
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> pdi(sz);
  if (!f.read(reinterpret_cast<char*>(pdi.data()), sz)) {
    fprintf(stderr, "[xdnac_rt] Failed to read PDI: %s\n", pdi_path);
    return nullptr;
  }

  auto* h = new XdnacDevice();
  int err = device::create(n_rows, n_cols, std::filesystem::path(), &h->dev);
  if (err != 0) {
    fprintf(stderr, "[xdnac_rt] device::create failed: errno=%d\n", err);
    delete h;
    return nullptr;
  }
  err = h->dev->create_hw_context(pdi, cu_name ? cu_name : "DPU", &h->ctx);
  if (err != 0) {
    fprintf(stderr, "[xdnac_rt] create_hw_context failed: errno=%d\n", err);
    delete h;
    return nullptr;
  }
  err = h->ctx->open_cu_context(cu_name ? cu_name : "DPU", &h->cu_idx);
  if (err != 0) {
    fprintf(stderr, "[xdnac_rt] open_cu_context failed: errno=%d\n", err);
    delete h;
    return nullptr;
  }
  h->hwq = h->ctx->get_hw_queue();
  return h;
}

void xdnac_close(XdnacDevice* h) {
  delete h;
}

XdnacBuffer* xdnac_alloc_bo(XdnacDevice* h, size_t size) {
  if (!h || size == 0) return nullptr;
  auto* buf = new XdnacBuffer();
  buf->size = size;
  int err = h->dev->alloc_bo(size, XCL_BO_FLAGS_HOST_ONLY, &buf->b);
  if (err != 0) {
    fprintf(stderr, "[xdnac_rt] alloc_bo(%zu) failed: errno=%d\n", size, err);
    delete buf;
    return nullptr;
  }
  buf->mapped = buf->b->map();
  if (!buf->mapped) {
    fprintf(stderr, "[xdnac_rt] map BO failed\n");
    delete buf;
    return nullptr;
  }
  return buf;
}

void* xdnac_bo_ptr(XdnacBuffer* buf) {
  return buf ? buf->mapped : nullptr;
}

uint64_t xdnac_bo_paddr(XdnacBuffer* buf) {
  return (buf && buf->b) ? buf->b->get_paddr() : 0;
}

int xdnac_bo_sync_h2d(XdnacBuffer* buf, size_t offset, size_t size) {
  if (!buf || !buf->b) return -1;
  return buf->b->sync(direction::host2device, size ? size : buf->size, offset);
}

int xdnac_bo_sync_d2h(XdnacBuffer* buf, size_t offset, size_t size) {
  if (!buf || !buf->b) return -1;
  return buf->b->sync(direction::device2host, size ? size : buf->size, offset);
}

void xdnac_free_bo(XdnacBuffer* buf) {
  delete buf;
}

XdnacTxnCmd* xdnac_prepare_txn(
    XdnacDevice* h,
    const uint32_t* txn_words,
    uint32_t num_words,
    XdnacBuffer** arg_bos,
    const uint64_t* arg_offsets,
    uint32_t num_args) {
  if (!h || !txn_words || num_words < 4) return nullptr;
  auto* tc = new XdnacTxnCmd();
  tc->num_words = num_words;
  size_t bytes = static_cast<size_t>(num_words) * sizeof(uint32_t);

  int err = h->dev->alloc_bo(bytes, XCL_BO_FLAGS_CACHEABLE, &tc->inst_bo);
  if (err != 0) {
    fprintf(stderr, "[xdnac_rt] alloc inst_bo(%zu) failed: %d\n", bytes, err);
    delete tc;
    return nullptr;
  }
  void* ptr = tc->inst_bo->map();
  memcpy(ptr, txn_words, bytes);
  tc->inst_bo->sync(direction::host2device);

  tc->cmd = std::make_unique<kernel>(h->dev->get_pdev(), ERT_START_CU);
  if (tc->cmd->init_errno() != 0) {
    fprintf(stderr, "[xdnac_rt] kernel init failed: %d\n", tc->cmd->init_errno());
    delete tc;
    return nullptr;
  }
  tc->cmd->set_cu_idx(h->cu_idx);
  tc->cmd->add_arg_64(3ull);  // kAmdxdnaControlCodeOpcode (XAie TXN)
  tc->cmd->add_arg_bo(*tc->inst_bo);
  tc->cmd->add_arg_32(num_words);
  for (uint32_t i = 0; i < num_args; ++i) {
    uint64_t off = arg_offsets ? arg_offsets[i] : 0;
    if (off == 0) {
      tc->cmd->add_arg_bo(*arg_bos[i]->b);
    } else {
      tc->cmd->add_arg_bo_at_offset(*arg_bos[i]->b, off);
    }
  }
  return tc;
}

int xdnac_run_txn(XdnacDevice* h, XdnacTxnCmd* tc, uint32_t timeout_ms) {
  if (!h || !tc || !tc->cmd) return -1;
  bo* cmd_bo = tc->cmd->get_exec_buf_bo();
  auto* pkt = reinterpret_cast<ert_packet*>(cmd_bo->map());
  pkt->state = ERT_CMD_STATE_NEW;
  int err = h->hwq->issue_command(cmd_bo);
  if (err != 0) {
    fprintf(stderr, "[xdnac_rt] issue_command failed: errno=%d\n", err);
    return -err;
  }
  // A signal (for example SIGTERM while the detector stops) interrupts the wait, not the command on the NPU:
  // wait again, so that the command finishes before the caller goes on (and before buffers are freed).
  int w;
  do {
    w = h->hwq->wait_command(cmd_bo, timeout_ms ? timeout_ms : 10000);
  } while (w == -EINTR);
  if (w <= 0) {
    fprintf(stderr, "[xdnac_rt] wait_command failed/timeout: %d\n", w);
    return (w == 0) ? -110 : w;
  }
  if (pkt->state != ERT_CMD_STATE_COMPLETED) {
    fprintf(stderr, "[xdnac_rt] ert command failed with state=%u\n", pkt->state);
    return -static_cast<int>(pkt->state);
  }
  return 0;
}

void xdnac_free_txn(XdnacTxnCmd* tc) {
  delete tc;
}

}  // extern "C"
