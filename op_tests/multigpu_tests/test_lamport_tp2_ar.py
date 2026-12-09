# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Two-GPU test for the TP2 Lamport one-shot AR + residual add + RMSNorm (+ per-token FP8).

python3 op_tests/multigpu_tests/test_lamport_tp2_ar.py [--gpus 0,1] [--iters 3000] [--bench]
"""

import argparse
import json
import os
import random
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

EPS = 1e-6


def ref(x_all, res, w):
    s = (x_all[0].float() + x_all[1].float()).to(torch.bfloat16)
    r = (s.float() + res.float()).to(torch.bfloat16)
    rf = r.float()
    y = rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()
    return y, r


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def worker(rank, args, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=2, device_id=torch.device(f"cuda:{rank}")
    )
    cpu = dist.new_group(backend="gloo")
    from aiter.dist.device_communicators.lamport_tp2_ar import LamportTP2AllReduce

    lam = LamportTP2AllReduce(cpu, torch.device(f"cuda:{rank}"))
    report, failures = {}, []

    def gather(x):
        xs = [torch.empty_like(x) for _ in range(2)]
        dist.all_gather(xs, x)
        return xs

    for H in (2048, 4096, 1024):
        torch.manual_seed(5)
        w = (1 + 0.1 * torch.randn(H, device="cuda")).to(torch.bfloat16)
        for M in (1, 2, 7, 64):
            torch.manual_seed(10 + rank)
            x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
            x[0, :5] = -0.0
            torch.manual_seed(3)
            res = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
            yr, rr = ref(gather(x), res, w)
            y, r = lam.fused_ar_rms(x, res, w, EPS)
            q, r2, s, y2 = lam.fused_ar_rms(x, res, w, EPS, quant=True, emit_bf16=True)
            q3, r3, s3 = lam.fused_ar_rms(x, res, w, EPS, quant=True, emit_bf16=False)
            ys = gather(y)
            case = {
                "err_out": rel(y, yr),
                "err_q": rel(q.float() * s, yr),
                "residual_exact": bool(
                    torch.equal(r, rr) and torch.equal(r2, rr) and torch.equal(r3, rr)
                ),
                "ranks_bitequal": bool(torch.equal(ys[0], ys[1])),
                "quant_paths_equal": bool(
                    torch.equal(q, q3) and torch.equal(s, s3) and torch.equal(y, y2)
                ),
            }
            report[f"H{H}_M{M}"] = case
            if not (
                case["residual_exact"]
                and case["ranks_bitequal"]
                and case["quant_paths_equal"]
                and case["err_out"] < 4e-3
                and case["err_q"] < 4e-2
            ):
                failures.append(f"H{H}_M{M}")

    # Skewed ranks, buffer reuse, varying batch sizes.
    H = 2048
    w = torch.ones(H, device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(77 + rank)
    bad = 0
    for it in range(args.iters):
        M = random.Random(it).choice([1, 1, 1, 2, 4, 33, 64])
        x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
        res = torch.zeros(M, H, device="cuda", dtype=torch.bfloat16)
        if it % 97 == rank * 13:
            time.sleep(0.002)
        _, r = lam.fused_ar_rms(x, res, w, EPS)
        if it % 5 == 0:
            xs = gather(x)
            bad += int(
                not torch.equal(r, (xs[0].float() + xs[1].float()).to(torch.bfloat16))
            )
    report["stress_mismatch"] = bad
    if bad:
        failures.append("stress")

    # CUDA graph replay of a chain of calls.
    xs = [torch.randn(4, H, device="cuda", dtype=torch.bfloat16) for _ in range(16)]
    res0 = torch.randn(4, H, device="cuda", dtype=torch.bfloat16)

    def chain():
        res = res0
        outs = []
        for x in xs:
            _, res, _ = lam.fused_ar_rms(x, res, w, EPS, quant=True, emit_bf16=False)
            outs.append(res)
        return outs

    eager = [t.clone() for t in chain()]
    g = torch.cuda.CUDAGraph()
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st), torch.cuda.graph(g, stream=st):
        graphed = chain()
    torch.cuda.current_stream().wait_stream(st)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    report["graph_matches_eager"] = all(
        torch.equal(a, b) for a, b in zip(eager, graphed)
    )
    if not report["graph_matches_eager"]:
        failures.append("graph")

    if args.bench:
        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

        ca = CustomAllreduce(cpu, torch.device(f"cuda:{rank}"))
        reps = 80

        def timed(fn):
            s2 = torch.cuda.Stream()
            s2.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s2):
                gg = torch.cuda.CUDAGraph()
                with ca.capture():
                    fn()
                    torch.cuda.synchronize()
                    dist.barrier(cpu)
                    with torch.cuda.graph(gg, stream=s2):
                        fn()
            torch.cuda.current_stream().wait_stream(s2)
            for _ in range(5):
                gg.replay()
            torch.cuda.synchronize()
            ts = []
            for _ in range(30):
                dist.barrier(cpu)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                a.record()
                gg.replay()
                b.record()
                torch.cuda.synchronize()
                ts.append(a.elapsed_time(b) * 1000 / reps)
            return sorted(ts)[len(ts) // 2]

        for M in (1, 4, 16, 64):
            bx = [
                torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
                for _ in range(reps)
            ]
            br = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)

            def run(kind, bx=bx, br=br):
                def f():
                    res = br
                    for x in bx:
                        if kind == "ca":
                            _, res = ca.custom_fused_ar_rms(x, res, w, EPS, True)
                        elif kind == "ca_quant":
                            _, res, _ = ca.custom_fused_ar_rms_quant(
                                x, res, w, EPS, True
                            )
                        elif kind == "lamport":
                            _, res = lam.fused_ar_rms(x, res, w, EPS)
                        else:
                            _, res, _ = lam.fused_ar_rms(
                                x, res, w, EPS, quant=True, emit_bf16=False
                            )

                return f

            report[f"us_M{M}"] = {
                k: round(timed(run(k)), 2)
                for k in ("ca", "lamport", "ca_quant", "lamport_quant")
            }
        ca.close()

    lam.close()
    if rank == 0:
        print(json.dumps(report, indent=1))
        print("FAILED: " + ", ".join(failures) if failures else "PASSED")
    dist.barrier(cpu)
    dist.destroy_process_group()
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", default=None, help="two visible device ids, e.g. 0,1")
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument(
        "--bench", action="store_true", help="also time against aiter custom fused AR"
    )
    args = p.parse_args()
    if args.gpus:
        os.environ["HIP_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"] = (
            args.gpus
        )
    port = 29500 + random.randint(0, 1000)
    mp.spawn(worker, args=(args, port), nprocs=2, join=True)
