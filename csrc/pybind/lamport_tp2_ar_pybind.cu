// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "aiter_stream.h"
#include "lamport_tp2_ar.h"
#include "rocm_ops.hpp"
#include <torch/extension.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND;
    m.def("lamport_tp2_alloc", &aiter::lamport_tp2_alloc, py::arg("bytes"));
    m.def("lamport_tp2_free", &aiter::lamport_tp2_free, py::arg("ptr"));
    m.def("lamport_tp2_ipc_handle", &aiter::lamport_tp2_ipc_handle, py::arg("ptr"));
    m.def("lamport_tp2_open_ipc_handle", &aiter::lamport_tp2_open_ipc_handle, py::arg("handle"));
    m.def("lamport_tp2_close_ipc_handle", &aiter::lamport_tp2_close_ipc_handle, py::arg("ptr"));
    m.def("lamport_tp2_fill_sentinel",
          &aiter::lamport_tp2_fill_sentinel,
          py::arg("ptr"),
          py::arg("elems"));
    m.def("lamport_tp2_ar_rmsnorm",
          &aiter::lamport_tp2_ar_rmsnorm,
          py::arg("inp"),
          py::arg("residual_in"),
          py::arg("weight"),
          py::arg("out"),
          py::arg("residual_out"),
          py::arg("q_out"),
          py::arg("scale_out"),
          py::arg("local_buf"),
          py::arg("peer_buf"),
          py::arg("counter"),
          py::arg("slot_elems"),
          py::arg("eps"));
}
