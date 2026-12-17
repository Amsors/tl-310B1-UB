import torch
from collections import Counter

torch.manual_seed(2)
import tilelang
import tilelang.language as T
from tilelang.utils.target import determine_platform

tilelang.disable_cache()


# Memory planning is the "address reuse" pass: it lets non-overlapping
# buffers (and the auto-injected sort/topk tmp buffers that aren't in
# T.annotate_address) share UB space.
pass_configs = {
    tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
}


@tilelang.jit(out_idx=[-1], workspace_idx=[-3], pass_configs=pass_configs)
def indexer(B, N2, G, S1, S2, D, TOP_K, VECTOR_BASEN, VECTOR_BASEG, BLOCK_M, BLOCK_N, BLOCK_K, input_dtype="float16", calc_dtype="float", MAX_S2=None):
    if MAX_S2 is not None:
        B = T.symbolic("B")
        S1 = T.symbolic("S1")
        S2 = T.symbolic("S2")
    score_capacity = S2 if MAX_S2 is None else (MAX_S2 + 31) // 32 * 32
    m300 = determine_platform() == "M300"
    # M300 executes Cube and Vector in one kernel body and shares its UB.
    threads = 1 if m300 else None
    vector_threads = 1 if m300 else 2

    def vector_id(binding):
        return 0 if m300 else binding[1]

    @T.prim_func
    def main(
        Query: T.Tensor((B, S1, N2, G * D), input_dtype),
        KEY: T.Tensor((B, S2, N2, D), input_dtype),
        QK_RES: T.Tensor((B, N2, S1, G, S2), calc_dtype),
        WEIGHTS: T.Tensor((B, S1, N2, G), calc_dtype),
        OUT: T.Tensor((B, N2, S1, TOP_K), "int"),
    ):
        rows_per_thread = T.ceildiv(S1, vector_threads)
        with T.Kernel(B * N2, threads=threads, is_npu=True) as binding:
            cid = T.get_block_binding()
            b_id = cid // N2
            n2_id = cid % N2

            with T.Scope("C"):
                Q_L1 = T.alloc_L1((BLOCK_M, BLOCK_K), input_dtype)
                K_L1 = T.alloc_L1((BLOCK_N, BLOCK_K), input_dtype)

                C_L0 = T.alloc_L0C((BLOCK_M, BLOCK_N), calc_dtype)

                T.barrier_all()
                for g in T.serial(G):
                    for m in T.serial(S1 // BLOCK_M):
                        for n in T.serial(S2 // BLOCK_N):
                            T.barrier_all()
                            T.copy(Query[b_id, m * BLOCK_M : (m + 1) * BLOCK_M, n2_id, g * D : (g + 1) * D], Q_L1)
                            T.barrier_all()
                            T.copy(KEY[b_id, n * BLOCK_N : (n + 1) * BLOCK_N, n2_id, 0:D], K_L1)
                            T.barrier_all()
                            T.gemm_v0(Q_L1, K_L1, C_L0, transpose_B=True, init=True)
                            T.barrier_all()
                            T.copy(
                                C_L0,
                                QK_RES[
                                    b_id, n2_id, m * BLOCK_M : (m + 1) * BLOCK_M, g, n * BLOCK_N : (n + 1) * BLOCK_N
                                ],  # [B, N2, S1, G, S2]
                                enable_relu=True,
                            )
                            T.barrier_all()
                if not m300:
                    T.set_cross_flag("FIX", 0)

            with T.Scope("V"):
                mm_res_ub = T.alloc_ub((VECTOR_BASEG, VECTOR_BASEN), calc_dtype)
                weight_ub = T.alloc_ub(VECTOR_BASEG, calc_dtype)
                reduce_tmp_ub = T.alloc_ub((VECTOR_BASEG, VECTOR_BASEN), calc_dtype)
                reduce_g_ub = T.alloc_ub(VECTOR_BASEN, calc_dtype)
                # Accumulate all S2 scores, then topk once
                score_accum_ub = T.alloc_ub(score_capacity, calc_dtype)
                topk_dst_ub = T.alloc_ub(2 * TOP_K, calc_dtype)
                topk_index_ub = T.alloc_ub(TOP_K, calc_dtype)
                output_ub = T.alloc_ub(TOP_K, "int")

                vid = vector_id(binding)
                s1_start_idx = vid * rows_per_thread
                s1_end_idx = T.min(s1_start_idx + rows_per_thread, S1)

                if not m300:
                    T.wait_cross_flag(0)
                for s1_id in T.serial(s1_start_idx, s1_end_idx):
                    T.barrier_all()
                    for s2_id in T.serial(S2 // VECTOR_BASEN):
                        T.barrier_all()
                        T.tile.fill(reduce_tmp_ub, 0)
                        T.tile.fill(reduce_g_ub, 0)
                        T.barrier_all()

                        for g_id in T.serial(G // VECTOR_BASEG):
                            T.barrier_all()
                            T.copy(
                                QK_RES[
                                    b_id,
                                    n2_id,
                                    s1_id,
                                    g_id * VECTOR_BASEG : (g_id + 1) * VECTOR_BASEG,
                                    s2_id * VECTOR_BASEN : (s2_id + 1) * VECTOR_BASEN,
                                ],
                                mm_res_ub,
                            )
                            T.barrier_all()
                            T.copy(WEIGHTS[b_id, s1_id, n2_id, g_id * VECTOR_BASEG : (g_id + 1) * VECTOR_BASEG], weight_ub)
                            T.barrier_all()
                            for i in range(VECTOR_BASEG):
                                T.barrier_all()
                                T.tile.mul(mm_res_ub[i, :], mm_res_ub[i, :], weight_ub[i])
                                T.barrier_all()
                            T.barrier_all()
                            T.tile.add(reduce_tmp_ub, mm_res_ub, reduce_tmp_ub)
                            T.barrier_all()
                        T.barrier_all()
                        T.reduce_sum(reduce_tmp_ub, reduce_g_ub, 0)
                        T.barrier_all()
                        # Accumulate scores into flat buffer
                        for i in range(VECTOR_BASEN):
                            score_accum_ub[s2_id * VECTOR_BASEN + i] = reduce_g_ub[i]
                        T.barrier_all()
                    # After all s2 iterations, extract top K
                    T.barrier_all()
                    T.tile.topk(topk_dst_ub, score_accum_ub, TOP_K, S2)
                    T.barrier_all()
                    if m300:
                        # Read the interleaved index lane directly from UB.
                        for i in T.serial(TOP_K):
                            output_ub[i] = T.cast(topk_dst_ub[2 * i + 1], "int32")
                    else:
                        T.tile.gather_mask(topk_index_ub, topk_dst_ub, "P1010")
                        T.barrier_all()
                        T.tile.cast(output_ub, topk_index_ub, "CAST_ROUND", TOP_K)
                    T.barrier_all()
                    T.copy(output_ub, OUT[b_id, n2_id, s1_id, 0:TOP_K])
                    T.barrier_all()

    return main


B = 2
N2 = 1
G = 32
S1 = 512
S2 = 4096
D = 64
TOP_K = 1024


def index_golden(q, k, weights):
    scores = torch.einsum("bsmgd,btmd->bmsgt", q.float(), k.float()).relu()
    weighted_scores = scores * weights.permute(0, 2, 1, 3, 4)
    return weighted_scores.sum(dim=3).topk(TOP_K, dim=3).indices.to(torch.int32)


def count_mismatches_last_dim(tensor1, tensor2):
    assert tensor1.shape[-1] == tensor2.shape[-1], "the last dimension of two tensors must be the same"
    last_dim = tensor1.shape[-1]
    tensor1_flat = tensor1.view(-1, last_dim)
    tensor2_flat = tensor2.view(-1, last_dim)

    total_mismatches = 0

    for i in range(tensor1_flat.shape[0]):
        row1 = tensor1_flat[i].tolist()
        row2 = tensor2_flat[i].tolist()

        counter1 = Counter(row1)
        counter2 = Counter(row2)

        diff = (counter1 - counter2) + (counter2 - counter1)
        total_mismatches += sum(diff.values())

    return total_mismatches // 2


def compare_tensors(tensor1, tensor2):
    if tensor1.shape != tensor2.shape:
        print("error: two tensors have different shapes")
        print(f"tensor1 shape: {tensor1.shape}")
        print(f"tensor2 shape: {tensor2.shape}")
        return

    diff_mask = tensor1 != tensor2

    if not torch.any(diff_mask):
        print("two tensors are completely the same")
        return

    diff_indices = torch.nonzero(diff_mask)

    print(f"found {len(diff_indices)} different elements:")
    print("index\t\ttensor1 value\t\ttensor2 value")
    print("-" * 40)

    for idx in diff_indices:
        idx_str = str(tuple(idx.tolist()))

        val1 = tensor1[tuple(idx)]
        val2 = tensor2[tuple(idx)]

        print(f"{idx_str}\t{val1.item()}\t\t{val2.item()}")


def test_indexer():
    func = indexer(B, N2, G, S1, S2, D, TOP_K, 256, 16, 64, 64, 64)

    q = torch.randn(B, S1, N2, G, D).half()
    k = torch.randn(B, S2, N2, D).half()
    weights = torch.randn(B, S1, N2, G, 1).float()

    golden_out = index_golden(q, k, weights)
    q_npu = q.view(B, S1, N2, -1).npu()
    npu_out = func(q_npu, k.npu(), weights.npu()).cpu()

    total_mismatches = count_mismatches_last_dim(golden_out, npu_out)
    accuracy = 1 - total_mismatches / (B * S1 * N2 * TOP_K)
    print(f"mismatch number: {total_mismatches}, accuracy: {accuracy}")
    assert accuracy > 0.99, "Lightning Indexer output differs from the CPU reference"
    print("Test passed!")


if __name__ == "__main__":
    test_indexer()
