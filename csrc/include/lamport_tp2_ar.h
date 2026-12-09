// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include <optional>
#include <torch/extension.h>

#define LAMPORT_TP2_NUM_SLOTS 3

namespace aiter {

int64_t lamport_tp2_alloc(int64_t bytes);
void lamport_tp2_free(int64_t ptr);
torch::Tensor lamport_tp2_ipc_handle(int64_t ptr);
int64_t lamport_tp2_open_ipc_handle(torch::Tensor& handle);
void lamport_tp2_close_ipc_handle(int64_t ptr);
void lamport_tp2_fill_sentinel(int64_t ptr, int64_t elems);

// out = rmsnorm(inp_rank0 + inp_rank1 + residual_in) * weight,
// residual_out = inp_rank0 + inp_rank1 + residual_in (each add rounded to bf16);
// optionally q_out/scale_out = dynamic per-token e4m3fnuz quant of out.
void lamport_tp2_ar_rmsnorm(torch::Tensor& inp,
                            torch::Tensor& residual_in,
                            torch::Tensor& weight,
                            std::optional<torch::Tensor> out,
                            torch::Tensor& residual_out,
                            std::optional<torch::Tensor> q_out,
                            std::optional<torch::Tensor> scale_out,
                            int64_t local_buf,
                            int64_t peer_buf,
                            torch::Tensor& counter,
                            int64_t slot_elems,
                            double eps);

} // namespace aiter
