// Modified for Q7 on 2026-12-20.
// Modified for Q3 on 2026-12-20. Portions from palmsnipe f151fcb (Apache-2.0).
//! Mistral 5 CUDA kernel handles, pooled slot buffers, shard loader, and BF16 logit sampler.
const std = @import("std");
const config_mod = @import("config.zig");
const cuda_api = @import("cuda_api.zig");
const cublas_mod = @import("cuda_cublas.zig");
const tp_plan = @import("tp_plan.zig");
const Cuda = cuda_api.Cuda;
const CUdeviceptr = cuda_api.CUdeviceptr;
const CUfunction = cuda_api.CUfunction;

const astra = @import("astra.zig");
pub const MAX_PREFILL_CHUNK: usize = 12288;
pub const MAX_DECODE_SLOTS: usize = 8;

pub const LinearKind = enum(u8) {
    none = 0,
    fp8 = 1,
    mxfp8 = 2,
    exl3 = 3,
};

pub const Fp8Linear = struct {
    kind: LinearKind = .none,
    w: CUdeviceptr = 0,
    scale: CUdeviceptr = 0,
    trellis: CUdeviceptr = 0,
    suh: CUdeviceptr = 0,
    svh: CUdeviceptr = 0,
    k_bits: u8 = 0,
    n_slices: u8 = 1,
    slice_rows: u32 = 0,
    mul1_count: u8 = 0,

    pub fn isLoaded(self: Fp8Linear) bool {
        return switch (self.kind) {
            .none => self.w != 0,
            .fp8, .mxfp8 => self.w != 0 and self.scale != 0,
            .exl3 => self.trellis != 0 and self.suh != 0 and self.svh != 0 and self.mul1_count >= self.n_slices and (self.k_bits == 3 or self.k_bits == 4 or self.k_bits == 5 or self.k_bits == 6 or self.k_bits == 8),
        };
    }
};

pub const Kernels = struct {
    mod: cuda_api.CUmodule,
    embed_init_batch: CUfunction,
    wide_read_rms_norm: CUfunction,
    wide_moe_dual_rms_norm: CUfunction,
    wide_write_dual_rms_norm: CUfunction,
    wide_read_dual_rms_norm: CUfunction,
    wide_write_read_rms_norm: CUfunction,
    wide_write: CUfunction,
    rms_norm: CUfunction,
    layer_norm: CUfunction,
    clamped_relu2: CUfunction,
    quantize_bf16_to_fp8: CUfunction,
    quant_x_fp8_row: CUfunction,
    epilogue_scale_bf16_inplace: CUfunction,
    f32_to_bf16: CUfunction,
    fp8_gemm_n2: CUfunction,
    fp8_lm_head_argmax_part: CUfunction,
    argmax_reduce: CUfunction,
    bf16_gemm_batch: CUfunction,
    bf16_gemm_batch_f32out: CUfunction,
    router_topk: CUfunction,
    mxfp4_moe_w1_vec: CUfunction,
    mxfp4_moe_w2_vec: CUfunction,
    p9_rot: CUfunction,
    p9_w1: CUfunction,
    ordered_w2: CUfunction,
    ordered_reduce: CUfunction,
    ordered_reduce_active_vec: CUfunction,
    p9_w2: CUfunction,
    moe_build_tiles: CUfunction,
    mxfp4_moe_w1_tc: CUfunction,
    mxfp4_moe_w2_tc: CUfunction,
    gdp_chain_fused: CUfunction,
    gdp_conv1d_silu_prefill: CUfunction,
    gdp_conv1d_save_state: CUfunction,
    gdp_log_decay_batch: CUfunction,
    gdp_prefill_recur: CUfunction,
    gdp_gated_rms_norm_batch: CUfunction,
    gdp_rollback_all: CUfunction,
    dsa_index_score_fp8_nq2: CUfunction,
    dsa_index_score_fp8_nq4: CUfunction,
    dsa_index_score_tc_fp8: CUfunction,
    dsa_index_score_tc_fp8_q16: CUfunction,
    q58_dsa_score_q32: CUfunction,
    exl3_moe_w1_k2_prefill: CUfunction,
    exl3_moe_w1_k3_prefill: CUfunction,
    exl3_moe_w1_k2_prefill_m32: CUfunction,
    exl3_moe_w1_k2_prefill_m64: CUfunction,
    exl3_moe_w1_k3_prefill_m32: CUfunction,
    exl3_moe_w1_k3_prefill_m64: CUfunction,
    exl3_moe_w2_k3_prefill_m32: CUfunction,
    exl3_moe_w2_k3_prefill_m64: CUfunction,
    exl3_dequant_k3_to_fp8: CUfunction,
    exl3_dequant_k4_to_fp8: CUfunction,
    exl3_dequant_k5_to_fp8: CUfunction,
    exl3_dequant_k6_to_fp8: CUfunction,
    exl3_dequant_k8_to_fp8: CUfunction,
    exl3_dequant_k3_to_bf16: CUfunction,
    exl3_dequant_k4_to_bf16: CUfunction,
    exl3_dequant_k5_to_bf16: CUfunction,
    exl3_dequant_k6_to_bf16: CUfunction,
    exl3_dequant_k8_to_bf16: CUfunction,
    exl3_rot_in_to_bf16: CUfunction,
    exl3_rot_in_to_fp8_row: CUfunction,
    quant_f16_to_fp8_row: CUfunction,
    exl3_epilogue_fwht_bf16: CUfunction,
    exl3_epilogue_fwht_relu2: CUfunction,
    exl3_unrotate_bf16_inplace: CUfunction,
    quant_bf16_to_fp8_row: CUfunction,
    amax_bf16_tensor: CUfunction,
    amax_bf16_pos: CUfunction,
    quant_bf16_to_fp8_tensor: CUfunction,
    clamped_relu2_to_fp8: CUfunction,
    epilogue_scale_bf16: CUfunction,
    epilogue_scale_relu2_bf16: CUfunction,
    gdp_rollback_snap: CUfunction,
    kv_write_fp8_batch: CUfunction,
    sparse_mqa_fp8_tiled: CUfunction,
    mqa_decode: CUfunction,
    q9_t256r128: CUfunction,
    q9_t128r64: CUfunction,
    q9_t128r32: CUfunction,
    q9_c1r1u6b: CUfunction,
    q9_c1r1u6f: CUfunction,
    q9_c1r4u6f: CUfunction,
    mqa_strict_quad: CUfunction,
    sparse_mqa_fp8_tc: CUfunction,
    sparse_mqa_fp8_tc_indexed_single: CUfunction,
    sparse_mqa_fp8_tc_indexed_pair: CUfunction,
    sparse_mqa_fp8_tc_indexed: CUfunction,
    mqa_copy_kv_pos: CUfunction,
    mtp_prep_input: CUfunction,
    mtp_advance_step: CUfunction,
    add_rms_norm: CUfunction,
    add_bf16: CUfunction,
    argmax_bf16_batch: CUfunction,
    sample_topp_bf16: CUfunction,
    mtp_verify_sample: CUfunction,
    mtp_verify_sample_parallel: CUfunction,
    mtp_verify_sample_batch: CUfunction,
    embed_lookup_vp_bf16: CUfunction,
    streams_from_bf16: CUfunction,
    mtp_prep_input_emb: CUfunction,
    tp_remap_experts: CUfunction,
    argmax_reduce_pair: CUfunction,
    tp_argmax_merge: CUfunction,
    tp_unstack_vocab: CUfunction,
    // EXL3 mul1 (K=3/6/8) + OCP MXFP8 kernels
    exl3_rot_in_bf16: CUfunction,
    exl3_linear_k3: CUfunction,
    exl3_linear_k4: CUfunction,
    q12_pack5: CUfunction,
    exl3_linear_k5: CUfunction,
    exl3_linear_k6: CUfunction,
    exl3_linear_k8: CUfunction,
    exl3_linear_sk_k3: CUfunction,
    exl3_linear_sk_k4: CUfunction,
    exl3_linear_sk_k5: CUfunction,
    exl3_linear_sk_k6: CUfunction,
    exl3_linear_sk_k8: CUfunction,
    exl3_linear_sk16_k3: CUfunction,
    exl3_linear_sk24_k3: CUfunction,
    exl3_linear_sk16_k4: CUfunction,
    exl3_linear_sk24_k4: CUfunction,
    exl3_linear_sk16_k5: CUfunction,
    exl3_linear_sk24_k5: CUfunction,
    exl3_linear_sk16_k6: CUfunction,
    exl3_linear_sk24_k6: CUfunction,
    exl3_linear_sk16_k8: CUfunction,
    exl3_linear_sk24_k8: CUfunction,
    exl3_split_finish_bf16: CUfunction,
    exl3_moe_w2_rot_in_inplace: CUfunction,
    exl3_moe_w2_k3_vec: CUfunction,
    moe_reduce_slots_f32_to_bf16: CUfunction,
    exl3_moe_w2_k3_tc: CUfunction,
    embed_lookup_vp_mxfp8: CUfunction,
    embed_lookup_vp_exl3_k8: CUfunction,
    mxfp8_gemm_bf16: CUfunction,
    mxfp8_dequant_to_bf16: CUfunction,
    argmax_local_pair_bf16: CUfunction,
    // DSA Lightning Indexer kernels
    kv_idx_write_fp8_batch: CUfunction,
    dsa_index_score_fp8: CUfunction,
    dsa_topk_select: CUfunction,
    // Turbo speculative decode kernels (fused MXFP4 shortlist draft lm_head + deduplicated grouped MoE)
    mxfp4_lm_head_argmax_part: CUfunction,
    q21_g2: CUfunction,
    q21_g3: CUfunction,
    q21_g4: CUfunction,
    q21_s4: CUfunction,
    mxfp4_lm_head_argmax_conf_part: CUfunction,
    mxfp4_moe_w1_grouped_small: CUfunction,
    mxfp4_moe_w1_v3_fused_rot: CUfunction,
    mxfp4_moe_w2_v3_sk4: CUfunction,
    mxfp4_moe_w2_tc_ordered: CUfunction,
    split_decay_beta_bf16: CUfunction,
    q44_quant_mxfp8: CUfunction,
    q44_mxfp4_w1_mxfp8_tc: CUfunction,
    q44_mxfp4_w2_mxfp8_tc_ordered: CUfunction,
    exl3_moe_w1_rot_in: CUfunction,
    exl3_moe_w1_k3_grouped_fused_rot: CUfunction,
    exl3_moe_w1_k2_grouped_fused_rot: CUfunction,
    exl3_moe_w2_k3_grouped_sk2: CUfunction,
    accum_hessian_bf16: CUfunction,
    roce_allreduce_bf16: CUfunction,
    roce_allreduce_wide_write_bf16: CUfunction,
    roce_allgather_argmax: CUfunction,
    roce_draft_conf_merge: CUfunction,
    // P25 MXFP8 MoE + BF16 wide residual + MXFP4 shortlist sampled draft
    p25_rot_mxfp8: CUfunction,
    p25_w1_mxfp8: CUfunction,
    p25_w2_mxfp8: CUfunction,
    p25_w2_mxfp8_ordered: CUfunction,
    streams_from_bf16_bf16: CUfunction,
    wide_read_rms_norm_bf16: CUfunction,
    wide_write_bf16: CUfunction,
    wide_read_dual_rms_norm_bf16: CUfunction,
    wide_write_read_rms_norm_bf16: CUfunction,
    wide_write_dual_rms_norm_bf16: CUfunction,
    wide_moe_dual_rms_norm_bf16: CUfunction,
    mxfp4_lm_head_logits: CUfunction,
    fill_bf16: CUfunction,
    scatter_shortlist_bf16: CUfunction,
    sparse_mqa_f16_fast: CUfunction,
    gdp_prefill_fused: CUfunction,
    gdp_wy_stage1: CUfunction,
    gdp_wy_stage2: CUfunction,
    gdp_wy_stage2_mark: CUfunction,
    ar_fp8_quant: CUfunction,
    ar_fp8_add_requant: CUfunction,
    ar_fp8_dequant: CUfunction,

    pub fn load(c: *const Cuda, cubin: []const u8) !Kernels {
        const mod = try c.loadModule(cubin);
        const gdp_wy_stage2 = try c.getFn(mod, "tf_ml5_gdp_wy_stage2");
        try c.setFuncMaxDynSmem(gdp_wy_stage2, 77824);
        const gdp_wy_stage2_mark = try c.getFn(mod, "tf_ml5_gdp_wy_stage2_mark");
        try c.setFuncMaxDynSmem(gdp_wy_stage2_mark, 77824);
        return .{
            .mod = mod,
            .embed_init_batch = try c.getFn(mod, "tf_ml5_embed_init_batch"),
            .wide_read_rms_norm = try c.getFn(mod, "tf_ml5_wide_read_rms_norm"),
            .wide_moe_dual_rms_norm = try c.getFn(mod, "tf_ml5_wide_moe_dual_rms_norm"),
            .wide_write_dual_rms_norm = try c.getFn(mod, "tf_ml5_wide_write_dual_rms_norm"),
            .wide_read_dual_rms_norm = try c.getFn(mod, "tf_ml5_wide_read_dual_rms_norm"),
            .wide_write_read_rms_norm = try c.getFn(mod, "tf_ml5_wide_write_read_rms_norm"),
            .wide_write = try c.getFn(mod, "tf_ml5_wide_write"),
            .rms_norm = try c.getFn(mod, "tf_ml5_rms_norm"),
            .layer_norm = try c.getFn(mod, "tf_ml5_layer_norm"),
            .clamped_relu2 = try c.getFn(mod, "tf_ml5_clamped_relu2"),
            .quantize_bf16_to_fp8 = try c.getFn(mod, "tf_ml5_quantize_bf16_to_fp8"),
            .quant_x_fp8_row = try c.getFn(mod, "tf_ml5_quant_x_fp8_row"),
            .epilogue_scale_bf16_inplace = try c.getFn(mod, "tf_ml5_epilogue_scale_bf16_inplace"),
            .f32_to_bf16 = try c.getFn(mod, "tf_ml5_f32_to_bf16"),
            .fp8_gemm_n2 = try c.getFn(mod, "tf_ml5_fp8_gemm_n2"),
            .fp8_lm_head_argmax_part = try c.getFn(mod, "tf_ml5_fp8_lm_head_argmax_part"),
            .argmax_reduce = try c.getFn(mod, "tf_ml5_argmax_reduce"),
            .bf16_gemm_batch = try c.getFn(mod, "tf_ml5_bf16_gemm_batch"),
            .bf16_gemm_batch_f32out = try c.getFn(mod, "tf_ml5_bf16_gemm_batch_f32out"),
            .router_topk = try c.getFn(mod, "tf_ml5_router_topk"),
            .mxfp4_moe_w1_vec = try c.getFn(mod, "tf_ml5_mxfp4_moe_w1_vec"),
            .mxfp4_moe_w2_vec = try c.getFn(mod, "tf_ml5_mxfp4_moe_w2_vec"),
            .p9_rot = try c.getFn(mod, "tf_ml5_p9_rot"),
            .p9_w1 = try c.getFn(mod, "tf_ml5_p9_w1"),
            .ordered_w2 = try c.getFn(mod, "tf_ml5_ordered_w2"),
            .ordered_reduce = try c.getFn(mod, "tf_ml5_ordered_reduce"),
            .ordered_reduce_active_vec = try c.getFn(mod, "tf_ml5_ordered_reduce_active_vec"),
            .p9_w2 = try c.getFn(mod, "tf_ml5_p9_w2"),
            .moe_build_tiles = try c.getFn(mod, "tf_ml5_moe_build_tiles"),
            .mxfp4_moe_w1_tc = try c.getFn(mod, "tf_ml5_mxfp4_moe_w1_tc"),
            .mxfp4_moe_w2_tc = try c.getFn(mod, "tf_ml5_mxfp4_moe_w2_tc"),
            .gdp_chain_fused = try c.getFn(mod, "tf_ml5_gdp_chain_fused"),
            .gdp_conv1d_silu_prefill = try c.getFn(mod, "tf_ml5_gdp_conv1d_silu_prefill"),
            .gdp_conv1d_save_state = try c.getFn(mod, "tf_ml5_gdp_conv1d_save_state"),
            .gdp_log_decay_batch = try c.getFn(mod, "tf_ml5_gdp_log_decay_batch"),
            .gdp_prefill_recur = try c.getFn(mod, "tf_ml5_gdp_prefill_recur"),
            .gdp_gated_rms_norm_batch = try c.getFn(mod, "tf_ml5_gdp_gated_rms_norm_batch"),
            .gdp_rollback_all = try c.getFn(mod, "tf_ml5_gdp_rollback_all"),
            .dsa_index_score_fp8_nq2 = try c.getFn(mod, "tf_ml5_dsa_index_score_fp8_nq2"),
            .dsa_index_score_fp8_nq4 = try c.getFn(mod, "tf_ml5_dsa_index_score_fp8_nq4"),
            .dsa_index_score_tc_fp8 = try c.getFn(mod, "tf_ml5_dsa_index_score_tc_fp8"),
            .dsa_index_score_tc_fp8_q16 = try c.getFn(mod, "q35_tf_ml5_dsa_index_score_tc_fp8"),
            .q58_dsa_score_q32 = try c.getFn(mod, "q58_tf_ml5_dsa_index_score_tc_fp8_q32"),
            .exl3_moe_w1_k2_prefill = try c.getFn(mod, "tf_ml5_exl3_moe_w1_k2_prefill"),
            .exl3_moe_w1_k3_prefill = try c.getFn(mod, "tf_ml5_exl3_moe_w1_k3_prefill"),
            .exl3_moe_w1_k2_prefill_m32 = try c.getFn(mod, "tf_ml5_exl3_moe_w1_k2_prefill_m32"),
            .exl3_moe_w1_k2_prefill_m64 = try c.getFn(mod, "tf_ml5_exl3_moe_w1_k2_prefill_m64"),
            .exl3_moe_w1_k3_prefill_m32 = try c.getFn(mod, "tf_ml5_exl3_moe_w1_k3_prefill_m32"),
            .exl3_moe_w1_k3_prefill_m64 = try c.getFn(mod, "tf_ml5_exl3_moe_w1_k3_prefill_m64"),
            .exl3_moe_w2_k3_prefill_m32 = try c.getFn(mod, "tf_ml5_exl3_moe_w2_k3_prefill_m32"),
            .exl3_moe_w2_k3_prefill_m64 = try c.getFn(mod, "tf_ml5_exl3_moe_w2_k3_prefill_m64"),
            .exl3_dequant_k3_to_fp8 = try c.getFn(mod, "tf_ml5_exl3_dequant_k3_to_fp8"),
            .exl3_dequant_k4_to_fp8 = try c.getFn(mod, "tf_ml5_exl3_dequant_k4_to_fp8"),
            .exl3_dequant_k5_to_fp8 = try c.getFn(mod, "tf_ml5_exl3_dequant_k5_to_fp8"),
            .exl3_dequant_k6_to_fp8 = try c.getFn(mod, "tf_ml5_exl3_dequant_k6_to_fp8"),
            .exl3_dequant_k8_to_fp8 = try c.getFn(mod, "tf_ml5_exl3_dequant_k8_to_fp8"),
            .exl3_dequant_k3_to_bf16 = try c.getFn(mod, "tf_ml5_exl3_dequant_k3_to_bf16"),
            .exl3_dequant_k4_to_bf16 = try c.getFn(mod, "tf_ml5_exl3_dequant_k4_to_bf16"),
            .exl3_dequant_k5_to_bf16 = try c.getFn(mod, "tf_ml5_exl3_dequant_k5_to_bf16"),
            .exl3_dequant_k6_to_bf16 = try c.getFn(mod, "tf_ml5_exl3_dequant_k6_to_bf16"),
            .exl3_dequant_k8_to_bf16 = try c.getFn(mod, "tf_ml5_exl3_dequant_k8_to_bf16"),
            .exl3_rot_in_to_bf16 = try c.getFn(mod, "tf_ml5_exl3_rot_in_to_bf16"),
            .exl3_rot_in_to_fp8_row = try c.getFn(mod, "tf_ml5_exl3_rot_in_to_fp8_row"),
            .quant_f16_to_fp8_row = try c.getFn(mod, "tf_ml5_quant_f16_to_fp8_row"),
            .exl3_epilogue_fwht_bf16 = try c.getFn(mod, "tf_ml5_exl3_epilogue_fwht_bf16"),
            .exl3_epilogue_fwht_relu2 = try c.getFn(mod, "tf_ml5_exl3_epilogue_fwht_relu2"),
            .exl3_unrotate_bf16_inplace = try c.getFn(mod, "tf_ml5_exl3_unrotate_bf16_inplace"),
            .quant_bf16_to_fp8_row = try c.getFn(mod, "tf_ml5_quant_bf16_to_fp8_row"),
            .amax_bf16_tensor = try c.getFn(mod, "tf_ml5_amax_bf16_tensor"),
            .amax_bf16_pos = try c.getFn(mod, "tf_ml5_amax_bf16_pos"),
            .quant_bf16_to_fp8_tensor = try c.getFn(mod, "tf_ml5_quant_bf16_to_fp8_tensor"),
            .clamped_relu2_to_fp8 = try c.getFn(mod, "tf_ml5_clamped_relu2_to_fp8"),
            .epilogue_scale_bf16 = try c.getFn(mod, "tf_ml5_epilogue_scale_bf16"),
            .epilogue_scale_relu2_bf16 = try c.getFn(mod, "tf_ml5_epilogue_scale_relu2_bf16"),
            .gdp_rollback_snap = try c.getFn(mod, "tf_ml5_gdp_rollback_snap"),
            .kv_write_fp8_batch = try c.getFn(mod, "tf_ml5_kv_write_fp8_batch"),
            .sparse_mqa_fp8_tiled = try c.getFn(mod, "tf_ml5_sparse_mqa_fp8_tiled"),
            .mqa_decode = try c.getFn(mod, "tf_ml5_mqa_decode"),
            .q9_t256r128 = try c.getFn(mod, "q9_t256r128"),
            .q9_t128r64 = try c.getFn(mod, "q9_t128r64"),
            .q9_t128r32 = try c.getFn(mod, "q9_t128r32"),
            .q9_c1r1u6b = try c.getFn(mod, "q9_c1r1u6b"),
            .q9_c1r1u6f = try c.getFn(mod, "q9_c1r1u6f"),
            .q9_c1r4u6f = try c.getFn(mod, "q9_c1r4u6f"),
            .mqa_strict_quad = try c.getFn(mod, "tf_ml5_mqa_strict_quad"),
            .sparse_mqa_fp8_tc = try c.getFn(mod, "tf_ml5_sparse_mqa_fp8_tc"),
            .sparse_mqa_fp8_tc_indexed_single = try c.getFn(mod, "tf_ml5_sparse_mqa_fp8_tc_indexed_single"),
            .sparse_mqa_fp8_tc_indexed_pair = try c.getFn(mod, "tf_ml5_sparse_mqa_fp8_tc_indexed_pair"),
            .sparse_mqa_fp8_tc_indexed = try c.getFn(mod, "tf_ml5_sparse_mqa_fp8_tc_indexed"),
            .mqa_copy_kv_pos = try c.getFn(mod, "tf_ml5_mqa_copy_kv_pos"),
            .mtp_prep_input = try c.getFn(mod, "tf_ml5_mtp_prep_input"),
            .mtp_advance_step = try c.getFn(mod, "tf_ml5_mtp_advance_step"),
            .add_rms_norm = try c.getFn(mod, "tf_ml5_add_rms_norm"),
            .add_bf16 = try c.getFn(mod, "tf_ml5_add_bf16"),
            .argmax_bf16_batch = try c.getFn(mod, "tf_ml5_argmax_bf16_batch"),
            .sample_topp_bf16 = try c.getFn(mod, "tf_ml5_sample_topp_bf16"),
            .mtp_verify_sample = try c.getFn(mod, "tf_ml5_mtp_verify_sample"),
            .mtp_verify_sample_parallel = try c.getFn(mod, "tf_ml5_mtp_verify_sample_parallel"),
            .mtp_verify_sample_batch = try c.getFn(mod, "tf_ml5_mtp_verify_sample_batch"),
            .embed_lookup_vp_bf16 = try c.getFn(mod, "tf_ml5_embed_lookup_vp_bf16"),
            .streams_from_bf16 = try c.getFn(mod, "tf_ml5_streams_from_bf16"),
            .mtp_prep_input_emb = try c.getFn(mod, "tf_ml5_mtp_prep_input_emb"),
            .tp_remap_experts = try c.getFn(mod, "tf_ml5_tp_remap_experts"),
            .argmax_reduce_pair = try c.getFn(mod, "tf_ml5_argmax_reduce_pair"),
            .tp_argmax_merge = try c.getFn(mod, "tf_ml5_tp_argmax_merge"),
            .tp_unstack_vocab = try c.getFn(mod, "tf_ml5_tp_unstack_vocab"),
            .exl3_rot_in_bf16 = try c.getFn(mod, "tf_ml5_exl3_rot_in_bf16"),
            .exl3_linear_k3 = try c.getFn(mod, "tf_ml5_exl3_linear_k3"),
            .exl3_linear_k4 = try c.getFn(mod, "tf_ml5_exl3_linear_k4"),
            .q12_pack5 = try c.getFn(mod, "tf_ml5_q12_pack5"),
            .exl3_linear_k5 = try c.getFn(mod, "tf_ml5_exl3_linear_k5"),
            .exl3_linear_k6 = try c.getFn(mod, "tf_ml5_exl3_linear_k6"),
            .exl3_linear_k8 = try c.getFn(mod, "tf_ml5_exl3_linear_k8"),
            .exl3_linear_sk_k3 = try c.getFn(mod, "tf_ml5_exl3_linear_sk_k3"),
            .exl3_linear_sk_k4 = try c.getFn(mod, "tf_ml5_exl3_linear_sk_k4"),
            .exl3_linear_sk_k5 = try c.getFn(mod, "tf_ml5_exl3_linear_sk_k5"),
            .exl3_linear_sk_k6 = try c.getFn(mod, "tf_ml5_exl3_linear_sk_k6"),
            .exl3_linear_sk_k8 = try c.getFn(mod, "tf_ml5_exl3_linear_sk_k8"),
            .exl3_linear_sk16_k3 = try c.getFn(mod, "tf_ml5_exl3_linear_sk16_k3"),
            .exl3_linear_sk24_k3 = try c.getFn(mod, "tf_ml5_exl3_linear_sk24_k3"),
            .exl3_linear_sk16_k4 = try c.getFn(mod, "tf_ml5_exl3_linear_sk16_k4"),
            .exl3_linear_sk24_k4 = try c.getFn(mod, "tf_ml5_exl3_linear_sk24_k4"),
            .exl3_linear_sk16_k5 = try c.getFn(mod, "tf_ml5_exl3_linear_sk16_k5"),
            .exl3_linear_sk24_k5 = try c.getFn(mod, "tf_ml5_exl3_linear_sk24_k5"),
            .exl3_linear_sk16_k6 = try c.getFn(mod, "tf_ml5_exl3_linear_sk16_k6"),
            .exl3_linear_sk24_k6 = try c.getFn(mod, "tf_ml5_exl3_linear_sk24_k6"),
            .exl3_linear_sk16_k8 = try c.getFn(mod, "tf_ml5_exl3_linear_sk16_k8"),
            .exl3_linear_sk24_k8 = try c.getFn(mod, "tf_ml5_exl3_linear_sk24_k8"),
            .exl3_split_finish_bf16 = try c.getFn(mod, "tf_ml5_exl3_split_finish_bf16"),
            .exl3_moe_w2_rot_in_inplace = try c.getFn(mod, "tf_ml5_exl3_moe_w2_rot_in_inplace"),
            .exl3_moe_w2_k3_vec = try c.getFn(mod, "tf_ml5_exl3_moe_w2_k3_vec"),
            .moe_reduce_slots_f32_to_bf16 = try c.getFn(mod, "tf_ml5_moe_reduce_slots_f32_to_bf16"),
            .exl3_moe_w2_k3_tc = try c.getFn(mod, "tf_ml5_exl3_moe_w2_k3_tc"),
            .embed_lookup_vp_mxfp8 = try c.getFn(mod, "tf_ml5_embed_lookup_vp_mxfp8"),
            .embed_lookup_vp_exl3_k8 = try c.getFn(mod, "tf_ml5_embed_lookup_vp_exl3_k8"),
            .mxfp8_gemm_bf16 = try c.getFn(mod, "tf_ml5_mxfp8_gemm_bf16"),
            .mxfp8_dequant_to_bf16 = try c.getFn(mod, "tf_ml5_mxfp8_dequant_to_bf16"),
            .argmax_local_pair_bf16 = try c.getFn(mod, "tf_ml5_argmax_local_pair_bf16"),
            .kv_idx_write_fp8_batch = try c.getFn(mod, "tf_ml5_kv_idx_write_fp8_batch"),
            .dsa_index_score_fp8 = try c.getFn(mod, "tf_ml5_dsa_index_score_fp8"),
            .dsa_topk_select = try c.getFn(mod, "tf_ml5_dsa_topk_select"),
            .mxfp4_lm_head_argmax_part = try c.getFn(mod, "tf_ml5_mxfp4_lm_head_argmax_part"),
            .q21_g2 = try c.getFn(mod, "q21_g2"),
            .q21_g3 = try c.getFn(mod, "q21_g3"),
            .q21_g4 = try c.getFn(mod, "q21_g4"),
            .q21_s4 = try c.getFn(mod, "q21_s4"),
            .mxfp4_lm_head_argmax_conf_part = try c.getFn(mod, "tf_ml5_mxfp4_lm_head_argmax_conf_part"),
            .mxfp4_moe_w1_grouped_small = try c.getFn(mod, "tf_ml5_mxfp4_moe_w1_grouped_small"),
            .mxfp4_moe_w1_v3_fused_rot = try c.getFn(mod, "tf_ml5_mxfp4_moe_w1_v3_fused_rot"),
            .mxfp4_moe_w2_v3_sk4 = try c.getFn(mod, "tf_ml5_mxfp4_moe_w2_v3_sk4"),
            .mxfp4_moe_w2_tc_ordered = try c.getFn(mod, "tf_ml5_mxfp4_moe_w2_tc_ordered"),
            .split_decay_beta_bf16 = try c.getFn(mod, "tf_ml5_split_decay_beta_bf16"),
            .q44_quant_mxfp8 = try c.getFn(mod, "tf_ml5_q44_quant_mxfp8"),
            .q44_mxfp4_w1_mxfp8_tc = try c.getFn(mod, "tf_ml5_q44_mxfp4_w1_mxfp8_tc"),
            .q44_mxfp4_w2_mxfp8_tc_ordered = try c.getFn(mod, "tf_ml5_q44_mxfp4_w2_mxfp8_tc_ordered"),
            .exl3_moe_w1_rot_in = try c.getFn(mod, "tf_ml5_exl3_moe_w1_rot_in"),
            .exl3_moe_w1_k3_grouped_fused_rot = try c.getFn(mod, "tf_ml5_exl3_moe_w1_k3_grouped_fused_rot"),
            .exl3_moe_w1_k2_grouped_fused_rot = try c.getFn(mod, "tf_ml5_exl3_moe_w1_k2_grouped_fused_rot"),
            .exl3_moe_w2_k3_grouped_sk2 = try c.getFn(mod, "tf_ml5_exl3_moe_w2_k3_grouped_sk2"),
            .accum_hessian_bf16 = try c.getFn(mod, "tf_ml5_accum_hessian_bf16"),
            .roce_allreduce_bf16 = try c.getFn(mod, "tf_ml5_roce_allreduce_bf16"),
            .roce_allreduce_wide_write_bf16 = try c.getFn(mod, "tf_ml5_roce_allreduce_wide_write_bf16"),
            .roce_allgather_argmax = try c.getFn(mod, "tf_ml5_roce_allgather_argmax"),
            .roce_draft_conf_merge = try c.getFn(mod, "tf_ml5_roce_draft_conf_merge"),
            .p25_rot_mxfp8 = try c.getFn(mod, "tf_ml5_p25_rot_mxfp8"),
            .p25_w1_mxfp8 = try c.getFn(mod, "tf_ml5_p25_w1_mxfp8"),
            .p25_w2_mxfp8 = try c.getFn(mod, "tf_ml5_p25_w2_mxfp8"),
            .p25_w2_mxfp8_ordered = try c.getFn(mod, "tf_ml5_p25_w2_mxfp8_ordered"),
            .streams_from_bf16_bf16 = try c.getFn(mod, "tf_ml5_streams_from_bf16_bf16"),
            .wide_read_rms_norm_bf16 = try c.getFn(mod, "tf_ml5_wide_read_rms_norm_bf16"),
            .wide_write_bf16 = try c.getFn(mod, "tf_ml5_wide_write_bf16"),
            .wide_read_dual_rms_norm_bf16 = try c.getFn(mod, "tf_ml5_wide_read_dual_rms_norm_bf16"),
            .wide_write_read_rms_norm_bf16 = try c.getFn(mod, "tf_ml5_wide_write_read_rms_norm_bf16"),
            .wide_write_dual_rms_norm_bf16 = try c.getFn(mod, "tf_ml5_wide_write_dual_rms_norm_bf16"),
            .wide_moe_dual_rms_norm_bf16 = try c.getFn(mod, "tf_ml5_wide_moe_dual_rms_norm_bf16"),
            .mxfp4_lm_head_logits = try c.getFn(mod, "tf_ml5_mxfp4_lm_head_logits"),
            .fill_bf16 = try c.getFn(mod, "tf_ml5_fill_bf16"),
            .scatter_shortlist_bf16 = try c.getFn(mod, "tf_ml5_scatter_shortlist_bf16"),
            .sparse_mqa_f16_fast = try c.getFn(mod, "tf_ml5_sparse_mqa_f16_fast"),
            .gdp_prefill_fused = try c.getFn(mod, "tf_ml5_gdp_prefill_fused"),
            .gdp_wy_stage1 = try c.getFn(mod, "tf_ml5_gdp_wy_stage1"),
            .gdp_wy_stage2 = gdp_wy_stage2,
            .gdp_wy_stage2_mark = gdp_wy_stage2_mark,
            .ar_fp8_quant = try c.getFn(mod, "tf_ml5_ar_fp8_quant"),
            .ar_fp8_add_requant = try c.getFn(mod, "tf_ml5_ar_fp8_add_requant"),
            .ar_fp8_dequant = try c.getFn(mod, "tf_ml5_ar_fp8_dequant"),
        };
    }
};

pub const WideConnWeights = struct {
    read_logit: CUdeviceptr = 0,
    write_logit: CUdeviceptr = 0,
    retention_logit: CUdeviceptr = 0,
};

pub const GdpWeights = struct {
    wq: Fp8Linear = .{},
    wk: Fp8Linear = .{},
    wv: Fp8Linear = .{},
    wo_gate: Fp8Linear = .{},
    wo: Fp8Linear = .{},
    w_decay: CUdeviceptr = 0,
    w_beta: CUdeviceptr = 0,
    w_decay_beta: CUdeviceptr = 0,
    q_conv1d: CUdeviceptr = 0,
    k_conv1d: CUdeviceptr = 0,
    v_conv1d: CUdeviceptr = 0,
    a_log: CUdeviceptr = 0,
    dt_bias: CUdeviceptr = 0,
    o_norm: CUdeviceptr = 0,
};

pub const DsaIndexerWeights = struct {
    q_input_norm_w: CUdeviceptr = 0,
    q_input_norm_b: CUdeviceptr = 0,
    wq_b: Fp8Linear = .{},
    wk: CUdeviceptr = 0,
    k_norm_w: CUdeviceptr = 0,
    k_norm_b: CUdeviceptr = 0,
    weights_proj: CUdeviceptr = 0,

    pub fn isLoaded(self: DsaIndexerWeights) bool {
        return self.q_input_norm_w != 0 and self.q_input_norm_b != 0 and
            self.wq_b.isLoaded() and self.wk != 0 and
            self.k_norm_w != 0 and self.k_norm_b != 0 and self.weights_proj != 0;
    }
};

pub const SparseMqaWeights = struct {
    wq: Fp8Linear = .{},
    wk: Fp8Linear = .{},
    wv: Fp8Linear = .{},
    wo: Fp8Linear = .{},
    indexer: DsaIndexerWeights = .{},
};

pub const DenseFfnWeights = struct {
    w1: Fp8Linear = .{},
    w2: Fp8Linear = .{},
};

pub const MoeWeights = struct {
    hidden_dim: u32 = 0,
    local_map: CUdeviceptr = 0,
    shortcut_read_logit: CUdeviceptr = 0,
    shortcut_pre_norm: CUdeviceptr = 0,
    gate: CUdeviceptr = 0,
    router_biases: CUdeviceptr = 0,
    down_proj: Fp8Linear = .{},
    expert_norm: CUdeviceptr = 0,
    up_proj: Fp8Linear = .{},
    shared_w1: Fp8Linear = .{},
    shared_w2: Fp8Linear = .{},
    w1_codes: CUdeviceptr = 0,
    w1_scales: CUdeviceptr = 0,
    // Optional EXL3 mul1 (K=2 or K=3) routed expert w1 with per-expert w1_suh[E, latent]
    w1_is_exl3: bool = false,
    w1_k_bits: u8 = 0,
    w1_trellis: CUdeviceptr = 0,
    w1_suh: CUdeviceptr = 0,
    w1_svh: CUdeviceptr = 0,
    w1_trellis_count: u32 = 0,
    w1_suh_count: u32 = 0,
    w1_svh_count: u32 = 0,
    w1_mul1_count: u32 = 0,
    w2_codes: CUdeviceptr = 0,
    w2_scales: CUdeviceptr = 0,
    // EXL3 mul1 K=3 routed expert w2 (when manifest uses EXL3 K=3 instead of MXFP4 w2)
    w2_is_exl3: bool = false,
    w2_trellis: CUdeviceptr = 0,
    w2_suh: CUdeviceptr = 0,
    w2_svh: CUdeviceptr = 0,
    w2_trellis_count: u32 = 0,
    w2_suh_count: u32 = 0,
    w2_svh_count: u32 = 0,
    w2_mul1_count: u32 = 0,
};

pub const LayerWeights = struct {
    spec: config_mod.LayerSpec,
    attn_norm: CUdeviceptr = 0,
    attn_conn: WideConnWeights = .{},
    gdp: GdpWeights = .{},
    mqa: SparseMqaWeights = .{},
    ffn_norm: CUdeviceptr = 0,
    ffn_conn: WideConnWeights = .{},
    dense_ffn: DenseFfnWeights = .{},
    moe: MoeWeights = .{},
    gdp_pool_idx: usize = 0,
    mqa_pool_idx: usize = 0,
};

pub const GdpPool = struct {
    s_pool: CUdeviceptr = 0,
    q_conv_pool: CUdeviceptr = 0,
    k_conv_pool: CUdeviceptr = 0,
    v_conv_pool: CUdeviceptr = 0,
};

pub const MqaPool = struct {
    k_pool: CUdeviceptr = 0,
    ks_pool: CUdeviceptr = 0,
    v_pool: CUdeviceptr = 0,
    vs_pool: CUdeviceptr = 0,
    k_idx_pool: CUdeviceptr = 0,
    ks_idx_pool: CUdeviceptr = 0,

    // A layer owner views one slice of its permanent pool. Its peer views a
    // scratch slot. The six arrays have the same row layout in either case.
    pub fn region(self: MqaPool, start: usize, hd: usize, idx: usize) MqaPool {
        return .{
            .k_pool = self.k_pool + start * hd,
            .ks_pool = self.ks_pool + start * 4,
            .v_pool = self.v_pool + start * hd,
            .vs_pool = self.vs_pool + start * 4,
            .k_idx_pool = self.k_idx_pool + start * idx,
            .ks_idx_pool = self.ks_idx_pool + start * 4,
        };
    }
};

pub const AllocTarget = struct {
    ptr: *CUdeviceptr,
    rule: tp_plan.ShardRule = .replicated,
    rows_out: ?*u32 = null,
};

pub const Fp8Target = struct {
    ptr: *Fp8Linear,
    rule: tp_plan.ShardRule = .replicated,
};

pub const Exl3SliceTarget = struct {
    ptr: *Fp8Linear,
    dst: CUdeviceptr,
};

pub const CheckedCopyTarget = struct {
    dst: CUdeviceptr,
    expected_bytes: usize,
    expected_dtype: []const u8,
    counter: *u32,
};

pub const Target = union(enum) {
    alloc_into: AllocTarget,
    copy_at: CUdeviceptr,
    checked_copy: CheckedCopyTarget,
    quant_fp8: Fp8Target,
    mxfp8_scale: Fp8Target,
    exl3_trellis: Fp8Target,
    exl3_suh: Fp8Target,
    exl3_svh: Fp8Target,
    exl3_mul1: *Fp8Linear,
    exl3_slice_copy: Exl3SliceTarget,
    exl3_w2_suh: CheckedCopyTarget,
    exl3_w2_mul1: *u32,
};

pub fn resolveDsaIndexerSuffix(sub: []const u8, idx: *DsaIndexerWeights) ?Target {
    if (!std.mem.startsWith(u8, sub, "attention.indexer.")) return null;
    const isub = sub["attention.indexer.".len..];
    if (std.mem.eql(u8, isub, "q_input_norm.weight")) return .{ .alloc_into = .{ .ptr = &idx.q_input_norm_w } };
    if (std.mem.eql(u8, isub, "q_input_norm.bias")) return .{ .alloc_into = .{ .ptr = &idx.q_input_norm_b } };
    if (resolveLinearSuffix(isub, "wq_b", &idx.wq_b, .replicated)) |t| return t;
    if (std.mem.eql(u8, isub, "wk.weight")) return .{ .alloc_into = .{ .ptr = &idx.wk } };
    if (std.mem.eql(u8, isub, "k_norm.weight")) return .{ .alloc_into = .{ .ptr = &idx.k_norm_w } };
    if (std.mem.eql(u8, isub, "k_norm.bias")) return .{ .alloc_into = .{ .ptr = &idx.k_norm_b } };
    if (std.mem.eql(u8, isub, "weights_proj.weight")) return .{ .alloc_into = .{ .ptr = &idx.weights_proj } };
    return null;
}

pub fn resolveLinearSuffix(sub: []const u8, base: []const u8, ptr: *Fp8Linear, rule: tp_plan.ShardRule) ?Target {
    if (!std.mem.startsWith(u8, sub, base)) return null;
    const suf = sub[base.len..];
    if (std.mem.eql(u8, suf, ".weight")) return .{ .quant_fp8 = .{ .ptr = ptr, .rule = rule } };
    if (std.mem.eql(u8, suf, ".weight_scale")) return .{ .mxfp8_scale = .{ .ptr = ptr, .rule = rule } };
    if (std.mem.eql(u8, suf, ".trellis")) return .{ .exl3_trellis = .{ .ptr = ptr, .rule = rule } };
    if (std.mem.eql(u8, suf, ".suh")) return .{ .exl3_suh = .{ .ptr = ptr, .rule = rule } };
    if (std.mem.eql(u8, suf, ".svh")) return .{ .exl3_svh = .{ .ptr = ptr, .rule = rule } };
    if (std.mem.eql(u8, suf, ".mul1")) return .{ .exl3_mul1 = ptr };
    return null;
}

pub fn resolveLayerTarget(cfg: *const config_mod.Config, tp: tp_plan.TpConfig, l: *LayerWeights, sub: []const u8) ?Target {
    if (std.mem.endsWith(u8, sub, ".qscale_weight")) return null;
    if (std.mem.startsWith(u8, sub, "experts.")) {
        const erest = sub["experts.".len..];
        const edot = std.mem.indexOfScalar(u8, erest, '.') orelse return null;
        const global_e = @import("expert_scan.zig").canonical(erest[0..edot]) catch return null;
        const e = tp.localExpertIndex(cfg, global_e) orelse return null;
        const esub = erest[edot + 1 ..];
        const hidden_e: usize = if (l.moe.hidden_dim != 0) l.moe.hidden_dim else cfg.moe.hiddenDimForLayer(l.spec.ckpt_index);
        const latent: usize = cfg.moe.expert_latent_dim;
        if (l.moe.w1_is_exl3) {
            const w1_trellis_bytes: usize = (latent / 16) * (hidden_e / 16) * (@as(usize, l.moe.w1_k_bits) * 16) * 2;
            if (std.mem.eql(u8, esub, "w1.trellis")) return .{ .checked_copy = .{ .dst = l.moe.w1_trellis + e * w1_trellis_bytes, .expected_bytes = w1_trellis_bytes, .expected_dtype = "I16", .counter = &l.moe.w1_trellis_count } };
            if (std.mem.eql(u8, esub, "w1.suh")) return .{ .checked_copy = .{ .dst = l.moe.w1_suh + e * latent * 2, .expected_bytes = latent * 2, .expected_dtype = "F16", .counter = &l.moe.w1_suh_count } };
            if (std.mem.eql(u8, esub, "w1.svh")) return .{ .checked_copy = .{ .dst = l.moe.w1_svh + e * hidden_e * 2, .expected_bytes = hidden_e * 2, .expected_dtype = "F16", .counter = &l.moe.w1_svh_count } };
            if (std.mem.eql(u8, esub, "w1.mul1")) return .{ .exl3_w2_mul1 = &l.moe.w1_mul1_count };
        } else {
            if (std.mem.eql(u8, esub, "w1.weight")) return .{ .copy_at = l.moe.w1_codes + e * hidden_e * (latent / 2) };
            if (std.mem.eql(u8, esub, "w1.weight_scale")) return .{ .copy_at = l.moe.w1_scales + e * hidden_e * (latent / 32) };
        }
        if (l.moe.w2_is_exl3) {
            const w2_trellis_bytes: usize = (hidden_e / 16) * (latent / 16) * (3 * 16) * 2;
            if (std.mem.eql(u8, esub, "w2.trellis")) return .{ .checked_copy = .{ .dst = l.moe.w2_trellis + e * w2_trellis_bytes, .expected_bytes = w2_trellis_bytes, .expected_dtype = "I16", .counter = &l.moe.w2_trellis_count } };
            if (std.mem.eql(u8, esub, "w2.suh")) return .{ .exl3_w2_suh = .{ .dst = l.moe.w2_suh + e * hidden_e * 2, .expected_bytes = hidden_e * 2, .expected_dtype = "F16", .counter = &l.moe.w2_suh_count } };
            if (std.mem.eql(u8, esub, "w2.svh")) return .{ .checked_copy = .{ .dst = l.moe.w2_svh + e * latent * 2, .expected_bytes = latent * 2, .expected_dtype = "F16", .counter = &l.moe.w2_svh_count } };
            if (std.mem.eql(u8, esub, "w2.mul1")) return .{ .exl3_w2_mul1 = &l.moe.w2_mul1_count };
            return null;
        } else {
            if (std.mem.eql(u8, esub, "w2.weight")) return .{ .copy_at = l.moe.w2_codes + e * latent * (hidden_e / 2) };
            if (std.mem.eql(u8, esub, "w2.weight_scale")) return .{ .copy_at = l.moe.w2_scales + e * latent * (hidden_e / 32) };
            return null;
        }
    }

    if (std.mem.eql(u8, sub, "attention_norm.weight")) return .{ .alloc_into = .{ .ptr = &l.attn_norm } };
    if (std.mem.eql(u8, sub, "attention_connection.reader.read_logit")) return .{ .alloc_into = .{ .ptr = &l.attn_conn.read_logit } };
    if (std.mem.eql(u8, sub, "attention_connection.writer.write_logit")) return .{ .alloc_into = .{ .ptr = &l.attn_conn.write_logit } };
    if (std.mem.eql(u8, sub, "attention_connection.writer.discount.retention_logit")) return .{ .alloc_into = .{ .ptr = &l.attn_conn.retention_logit } };

    if (l.spec.mixer == .gdp) {
        if (resolveLinearSuffix(sub, "attention.wq", &l.gdp.wq, .row_slice)) |t| return t;
        if (resolveLinearSuffix(sub, "attention.wk", &l.gdp.wk, .row_slice)) |t| return t;
        if (resolveLinearSuffix(sub, "attention.wv", &l.gdp.wv, .row_slice)) |t| return t;
        if (resolveLinearSuffix(sub, "attention.wo_gate", &l.gdp.wo_gate, .row_slice)) |t| return t;
        if (resolveLinearSuffix(sub, "attention.wo", &l.gdp.wo, .col_slice)) |t| return t;
        if (std.mem.eql(u8, sub, "attention.w_decay.weight")) return .{ .alloc_into = .{ .ptr = &l.gdp.w_decay, .rule = .row_slice } };
        if (std.mem.eql(u8, sub, "attention.w_beta.weight")) return .{ .alloc_into = .{ .ptr = &l.gdp.w_beta, .rule = .row_slice } };
        if (std.mem.eql(u8, sub, "attention.q_conv1d.weight")) return .{ .alloc_into = .{ .ptr = &l.gdp.q_conv1d, .rule = .row_slice } };
        if (std.mem.eql(u8, sub, "attention.k_conv1d.weight")) return .{ .alloc_into = .{ .ptr = &l.gdp.k_conv1d, .rule = .row_slice } };
        if (std.mem.eql(u8, sub, "attention.v_conv1d.weight")) return .{ .alloc_into = .{ .ptr = &l.gdp.v_conv1d, .rule = .row_slice } };
        if (std.mem.eql(u8, sub, "attention.decay.A_log")) return .{ .alloc_into = .{ .ptr = &l.gdp.a_log, .rule = .row_slice } };
        if (std.mem.eql(u8, sub, "attention.decay.dt_bias")) return .{ .alloc_into = .{ .ptr = &l.gdp.dt_bias, .rule = .row_slice } };
        if (std.mem.eql(u8, sub, "attention.o_norm.weight")) return .{ .alloc_into = .{ .ptr = &l.gdp.o_norm, .rule = .row_slice } };
    } else if (l.spec.mixer == .sparse_mqa) {
        if (resolveLinearSuffix(sub, "attention.wq", &l.mqa.wq, .row_slice)) |t| return t;
        if (resolveLinearSuffix(sub, "attention.wk", &l.mqa.wk, .replicated)) |t| return t;
        if (resolveLinearSuffix(sub, "attention.wv", &l.mqa.wv, .replicated)) |t| return t;
        if (resolveLinearSuffix(sub, "attention.wo", &l.mqa.wo, .col_slice)) |t| return t;
        if (resolveDsaIndexerSuffix(sub, &l.mqa.indexer)) |t| return t;
    }

    if (std.mem.eql(u8, sub, "ffn_norm.weight")) return .{ .alloc_into = .{ .ptr = &l.ffn_norm } };
    if (std.mem.eql(u8, sub, "ffn_connection.reader.read_logit")) return .{ .alloc_into = .{ .ptr = &l.ffn_conn.read_logit } };
    if (std.mem.eql(u8, sub, "ffn_connection.writer.write_logit")) return .{ .alloc_into = .{ .ptr = &l.ffn_conn.write_logit } };
    if (std.mem.eql(u8, sub, "ffn_connection.writer.discount.retention_logit")) return .{ .alloc_into = .{ .ptr = &l.ffn_conn.retention_logit } };

    if (l.spec.ffn == .dense_ffn) {
        if (resolveLinearSuffix(sub, "ffn.ffn.w1", &l.dense_ffn.w1, .row_slice)) |t| return t;
        if (resolveLinearSuffix(sub, "ffn.ffn.w2", &l.dense_ffn.w2, .col_slice)) |t| return t;
    } else if (l.spec.ffn == .moe) {
        if (std.mem.eql(u8, sub, "shortcut_moe_reader.read_logit")) return .{ .alloc_into = .{ .ptr = &l.moe.shortcut_read_logit } };
        if (std.mem.eql(u8, sub, "shortcut_moe_pre_norm.weight")) return .{ .alloc_into = .{ .ptr = &l.moe.shortcut_pre_norm } };
        if (std.mem.eql(u8, sub, "gate.weight")) return .{ .alloc_into = .{ .ptr = &l.moe.gate } };
        if (std.mem.eql(u8, sub, "router_biases")) return .{ .alloc_into = .{ .ptr = &l.moe.router_biases } };
        if (resolveLinearSuffix(sub, "routed_expert_down_proj", &l.moe.down_proj, .replicated)) |t| return t;
        if (std.mem.eql(u8, sub, "routed_expert_norm.weight")) return .{ .alloc_into = .{ .ptr = &l.moe.expert_norm } };
        if (resolveLinearSuffix(sub, "routed_expert_up_proj", &l.moe.up_proj, .replicated)) |t| return t;
        if (resolveLinearSuffix(sub, "shared_experts.w1", &l.moe.shared_w1, .row_slice)) |t| return t;
        if (resolveLinearSuffix(sub, "shared_experts.w2", &l.moe.shared_w2, .col_slice)) |t| return t;
    }
    return null;
}

pub fn allocRuntimeBuffers(self: anytype) !void {
    const cfg = &self.cfg;
    const tp = self.tp;
    const ns: usize = self.num_slots;
    const mb = self.options.capacity();
    const loc_gdp_qk: usize = tp.localGdpQkHeads(cfg);
    const loc_gdp_v: usize = tp.localGdpVHeads(cfg);
    const loc_mqa_h: usize = tp.localMqaHeads(cfg);
    const loc_dense_h: usize = tp.localDenseHidden(cfg);
    const loc_shared_h: usize = tp.localSharedHidden(cfg);
    const loc_E: usize = tp.localExperts(cfg);
    const loc_vocab: usize = tp.localVocab(cfg);
    const q_dim: usize = loc_gdp_qk * cfg.gdp.qk_head_dim;
    const k_dim: usize = q_dim * cfg.gdp.num_householder;
    const v_dim: usize = loc_gdp_v * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
    const o_dim: usize = loc_gdp_v * cfg.gdp.v_head_dim;
    const dim: usize = cfg.dim;
    const E: usize = cfg.moe.num_experts;
    const hidden_e: usize = cfg.moe.expert_hidden_dim;
    const latent: usize = cfg.moe.expert_latent_dim;

    for (self.gdp_pools) |*gp| {
        gp.s_pool = try self.trackAlloc(ns * loc_gdp_qk * cfg.gdp.qk_head_dim * cfg.gdp.v_head_dim * 4);
        gp.q_conv_pool = try self.trackAlloc(ns * q_dim * 3 * 2);
        gp.k_conv_pool = try self.trackAlloc(ns * k_dim * 3 * 2);
        gp.v_conv_pool = try self.trackAlloc(ns * v_dim * 3 * 2);
    }
    const kv_rows: usize = if (self.kv_pool.enabled) @as(usize, self.max_seq) else ns * @as(usize, self.max_seq);
    for (self.mqa_pools, 0..) |*mp, i| {
        mp.* = .{};
        if (!tp_plan.ownsPool(self.kv_shard, tp.rank, i)) continue;
        mp.k_pool = try self.trackAlloc(kv_rows * cfg.head_dim);
        mp.ks_pool = try self.trackAlloc(kv_rows * 4);
        mp.v_pool = try self.trackAlloc(kv_rows * cfg.head_dim);
        mp.vs_pool = try self.trackAlloc(kv_rows * 4);
        if (self.dsa_indexer_enabled) {
            mp.k_idx_pool = try self.trackAlloc(kv_rows * cfg.dsa.head_dim);
            mp.ks_idx_pool = try self.trackAlloc(kv_rows * 4);
        }
    }

    if (self.prefill_stage) {
        const ms: usize = self.max_seq;
        self.stage_pool = .{
            .k_pool = try self.trackAlloc(ms * cfg.head_dim),
            .ks_pool = try self.trackAlloc(ms * 4),
            .v_pool = try self.trackAlloc(ms * cfg.head_dim),
            .vs_pool = try self.trackAlloc(ms * 4),
            .k_idx_pool = try self.trackAlloc(ms * cfg.dsa.head_dim),
            .ks_idx_pool = try self.trackAlloc(ms * 4),
        };
        self.stage_ids = try self.trackAlloc(mb * 4);
        try self.cuda.zero(self.stage_ids, mb * 4);
    }
    self.d_token_ids = try self.trackAlloc(mb * 4);
    self.d_slot_ids = try self.trackAlloc(mb * 4);
    self.d_positions = try self.trackAlloc(mb * 4);
    self.streams = try self.trackAlloc(mb * cfg.wide_residual.num_residuals * dim * 4);
    self.norm_buf = try self.trackAlloc(mb * dim * 2);
    self.shortcut_buf = try self.trackAlloc(mb * dim * 2);
    self.mixer_out = try self.trackAlloc(mb * dim * 2);
    self.ffn_in = try self.trackAlloc(mb * dim * 2);
    self.ffn_out = try self.trackAlloc(mb * dim * 2);
    // Single contiguous buffer holding `[shared_out (B*dim) | latent_out (B*latent)]` for fused MoE AllReduce.
    self.tp_moe_buf = try self.trackAlloc(mb * (dim + latent) * 2);
    self.shared_out = self.tp_moe_buf;
    self.routed_out = try self.trackAlloc(mb * dim * 2);
    self.dense_inter = try self.trackAlloc(mb * @max(loc_dense_h, loc_shared_h) * 2);
    const Scratch = @import("workspace.zig");
    const gdp_layout = Scratch.Slots(6).make(.{ mb * q_dim * 2, mb * k_dim * 2, mb * v_dim * 2, mb * q_dim * 2, mb * k_dim * 2, mb * v_dim * 2 });
    const mqa_layout = Scratch.Slots(11).make(.{ mb * loc_mqa_h * cfg.head_dim * 2, mb * @as(usize, cfg.head_dim) * 2, mb * @as(usize, cfg.head_dim) * 2, mb * loc_mqa_h * cfg.head_dim * 2, if (self.dsa_indexer_enabled or self.mtp_dsa_indexer_enabled) mb * dim * 2 else 0, if (self.dsa_indexer_enabled or self.mtp_dsa_indexer_enabled) mb * @as(usize, cfg.dsa.n_heads) * @as(usize, cfg.dsa.head_dim) * 2 else 0, if (self.dsa_indexer_enabled or self.mtp_dsa_indexer_enabled) mb * @as(usize, cfg.dsa.head_dim) * 2 else 0, if (self.dsa_indexer_enabled or self.mtp_dsa_indexer_enabled) mb * @as(usize, cfg.dsa.head_dim) * 2 else 0, if (self.dsa_indexer_enabled or self.mtp_dsa_indexer_enabled) mb * @as(usize, cfg.dsa.n_heads) * 4 else 0, if (self.dsa_indexer_enabled or self.mtp_dsa_indexer_enabled) @as(usize, self.options.tile) * self.max_seq * 4 else 0, if (self.dsa_indexer_enabled or self.mtp_dsa_indexer_enabled) mb * @as(usize, cfg.dsa.topk) * 4 else 0 });
    const mixer_area = try self.trackAlloc(@max(gdp_layout.total, mqa_layout.total));
    std.debug.print("[scratch] mixers avoid {d} bytes\n", .{@min(gdp_layout.total, mqa_layout.total)});
    self.gdp_q = gdp_layout.slices[0].at(mixer_area);
    self.gdp_k = gdp_layout.slices[1].at(mixer_area);
    self.gdp_v = gdp_layout.slices[2].at(mixer_area);
    self.gdp_q_c = gdp_layout.slices[3].at(mixer_area);
    self.gdp_k_c = gdp_layout.slices[4].at(mixer_area);
    self.gdp_v_c = gdp_layout.slices[5].at(mixer_area);
    self.gdp_gate = try self.trackAlloc(mb * o_dim * 2);
    self.gdp_decay_logit = try self.trackAlloc(mb * loc_gdp_v * 2);
    self.gdp_beta_logit = try self.trackAlloc(mb * loc_gdp_v * cfg.gdp.num_householder * 2);
    self.gdp_g = try self.trackAlloc(mb * loc_gdp_v * 4);
    self.gdp_out = try self.trackAlloc(mb * o_dim * 2);
    self.gdp_norm_out = try self.trackAlloc(mb * o_dim * 2);
    if (self.kv_shard) self.peer_q = try self.trackAlloc(mb * loc_mqa_h * cfg.head_dim * 2);
    self.mqa_q = mqa_layout.slices[0].at(mixer_area);
    self.mqa_k = mqa_layout.slices[1].at(mixer_area);
    self.mqa_v = mqa_layout.slices[2].at(mixer_area);
    self.mqa_out = mqa_layout.slices[3].at(mixer_area);
    self.router_logits = try self.trackAlloc(mb * E * 4);
    self.top_ids = try self.trackAlloc(mb * 16 * 4);
    self.top_weights = try self.trackAlloc(mb * 16 * 4);
    self.latent_in = try self.trackAlloc(mb * latent * 2);
    self.moe_inter = try self.trackAlloc(mb * @as(usize, cfg.moe.num_experts_per_tok) * hidden_e * 2);
    // `latent_out` aliases the tail of `tp_moe_buf` (no duplicate 12 MiB allocation).
    self.latent_out = self.tp_moe_buf + mb * dim * 2;
    // `latent_out_f32` is used by TC prefill (`B * latent`) AND atomic-free SK=4 small-batch (`B < 32`) EXL3 w2 (`B * topk * 4 * latent`).
    const latent_f32_rows: usize = @max(mb, 32 * @as(usize, cfg.moe.num_experts_per_tok) * 4);
    self.latent_out_f32 = try self.trackAlloc(latent_f32_rows * latent * 4);
    self.latent_norm = try self.trackAlloc(mb * latent * 2);
    self.moe_offsets = try self.trackAlloc((loc_E + 1) * 4);
    self.moe_sorted_tok = try self.trackAlloc(mb * @as(usize, cfg.moe.num_experts_per_tok) * 4);
    self.moe_sorted_slot = try self.trackAlloc(mb * @as(usize, cfg.moe.num_experts_per_tok) * 4);
    const max_tiles: usize = loc_E + (mb * @as(usize, cfg.moe.num_experts_per_tok)) / 128 + 64;
    self.moe_tile_expert = try self.trackAlloc(max_tiles * 4);
    self.moe_tile_start = try self.trackAlloc(max_tiles * 4);
    self.moe_tile_cnt = try self.trackAlloc(max_tiles * 4);
    self.moe_num_tiles = try self.trackAlloc(4);
    const logits_rows = @max(ns, if (self.mtp_enabled) tp_plan.max_verify_rows else tp_plan.solo_verify_rows);
    self.logits_buf = try self.trackAlloc(logits_rows * @as(usize, cfg.vocab_size) * 2);
    self.argmax_buf = try self.trackAlloc(mb * 4);
    if (tp.isDistributed()) {
        self.tp_logits_local = try self.trackAlloc(logits_rows * loc_vocab * 2);
        self.tp_logits_gathered = try self.trackAlloc(logits_rows * @as(usize, cfg.vocab_size) * 2);
        self.tp_argmax_local_vals = try self.trackAlloc(mb * 4);
        self.tp_argmax_local_ids = try self.trackAlloc(mb * 4);
        self.tp_argmax_all_vals = try self.trackAlloc(@as(usize, tp.size) * mb * 4);
        self.tp_argmax_all_ids = try self.trackAlloc(@as(usize, tp.size) * mb * 4);
    }
    self.d_temps = try self.trackAlloc(MAX_DECODE_SLOTS * 4);
    self.d_top_ps = try self.trackAlloc(MAX_DECODE_SLOTS * 4);
    self.d_min_ps = try self.trackAlloc(MAX_DECODE_SLOTS * 4);
    self.d_seeds = try self.trackAlloc(MAX_DECODE_SLOTS * 8);
    if (self.has_exl3) {
        const max_exl3_k: usize = @max(@max(2 * dim, loc_dense_h), @max(@max(loc_shared_h, loc_mqa_h * cfg.head_dim), hidden_e));
        const xh_elems: usize = @max(mb * max_exl3_k, mb * @as(usize, cfg.moe.num_experts_per_tok) * latent);
        self.exl3_xh = try self.trackAlloc(xh_elems * 2);
        // Split-K partials for up to 16 MTP verification rows. Non-MTP
        // engines keep the previous eight-row allocation.
        const split_rows = if (self.mtp_enabled) tp_plan.max_verify_rows else MAX_DECODE_SLOTS;
        self.exl3_split_f32 = try self.trackAlloc(8 * split_rows * 8192 * 4);
        self.exl3_counters = try self.trackAlloc(4096 * 4);
        try self.cuda.zero(self.exl3_counters, 4096 * 4);
    }
    if (self.dsa_indexer_enabled or self.mtp_dsa_indexer_enabled) {
        self.dsa_q_in = mqa_layout.slices[4].at(mixer_area);
        self.dsa_q = mqa_layout.slices[5].at(mixer_area);
        self.dsa_k_raw = mqa_layout.slices[6].at(mixer_area);
        self.dsa_k = mqa_layout.slices[7].at(mixer_area);
        self.dsa_w = mqa_layout.slices[8].at(mixer_area);
        self.dsa_scores = mqa_layout.slices[9].at(mixer_area);
        self.dsa_topk_idx = mqa_layout.slices[10].at(mixer_area);
    }
}

const expert_scan = @import("expert_scan.zig");
pub const ManifestScan = struct {
    index_hash: [32]u8,
    headers: std.AutoHashMapUnmanaged([32]u8, [32]u8) = .empty,
    index_path: []u8,
    k3_masks_path: ?[]u8 = null,
    layer_w1_exl3_k: []u8,
    layer_w2_exl3: []bool,
    has_exl3_trunk: bool = false,
    has_exl3_w1: bool = false,
    has_exl3_w2: bool = false,
    lm_head_sliced_exl3: bool = false,
    embed_sliced_exl3: bool = false,
    embed_mxfp8: bool = false,
    mtp_compatible: bool = false,
    mtp_w1_exl3_k: u8 = 0,
    mtp_w2_exl3: bool = false,
    has_dsa_indexer: bool = false,
    mtp_has_dsa_indexer: bool = false,

    pub fn deinit(self: *ManifestScan, a: std.mem.Allocator) void {
        self.headers.deinit(a);
        a.free(self.index_path);
        if (self.k3_masks_path) |p| a.free(p);
        a.free(self.layer_w1_exl3_k);
        a.free(self.layer_w2_exl3);
    }

    pub fn anyExl3(self: *const ManifestScan) bool {
        return self.has_exl3_trunk or self.has_exl3_w1 or self.has_exl3_w2 or self.lm_head_sliced_exl3 or self.embed_sliced_exl3;
    }
};

/// Resolves and scans either an explicit multi-root manifest (`manifest.json`) or `consolidated.safetensors.index.json`.
pub fn scanIndexOrManifest(
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    explicit_manifest: ?[]const u8,
    explicit_k3_masks: ?[]const u8,
    cfg: *const config_mod.Config,
    tp: tp_plan.TpConfig,
) !ManifestScan {
    var index_path: []u8 = undefined;
    if (explicit_manifest) |mp| {
        index_path = try a.dupe(u8, mp);
    } else {
        const m_candidate = try std.fs.path.join(a, &.{ dir, "manifest.json" });
        const has_m = blk: {
            const f = std.Io.Dir.cwd().openFile(io, m_candidate, .{}) catch break :blk false;
            f.close(io);
            break :blk true;
        };
        if (has_m) {
            index_path = m_candidate;
        } else {
            a.free(m_candidate);
            index_path = try std.fs.path.join(a, &.{ dir, "consolidated.safetensors.index.json" });
        }
    }
    errdefer a.free(index_path);

    const layer_w1_exl3_k = try a.alloc(u8, cfg.layers.len);
    errdefer a.free(layer_w1_exl3_k);
    @memset(layer_w1_exl3_k, 0);

    const layer_w2_exl3 = try a.alloc(bool, cfg.layers.len);
    errdefer a.free(layer_w2_exl3);
    @memset(layer_w2_exl3, false);

    const idx_text = try std.Io.Dir.cwd().readFileAlloc(io, index_path, a, .limited(128 << 20));
    defer a.free(idx_text);
    const parsed = std.json.parseFromSlice(std.json.Value, a, idx_text, .{}) catch |err| switch (err) {
        error.DuplicateField => return error.DuplicateExpertWeight,
        else => return err,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadManifestJson;
    const root_obj = parsed.value.object;
    const wm_val = root_obj.get("weight_map") orelse return error.MissingWeightMap;
    if (wm_val != .object) return error.BadWeightMap;
    const wm = wm_val.object;

    var res = ManifestScan{
        .index_hash = expert_scan.digest(idx_text),
        .index_path = index_path,
        .layer_w1_exl3_k = layer_w1_exl3_k,
        .layer_w2_exl3 = layer_w2_exl3,
    };
    errdefer res.headers.deinit(a);
    errdefer if (res.k3_masks_path) |p| a.free(p);

    if (explicit_k3_masks) |kp| {
        res.k3_masks_path = try a.dupe(u8, kp);
    } else if (root_obj.get("k3_zero_col_masks")) |km| {
        if (km == .object) {
            if (km.object.get("path")) |pv| {
                if (pv == .string and pv.string.len > 0) {
                    res.k3_masks_path = try a.dupe(u8, pv.string);
                }
            }
        }
    }

    var sbuf: [64]u8 = undefined;
    const sl0: usize = @as(usize, tp.rank) * (8 / tp.size);
    const out_probe = std.fmt.bufPrint(&sbuf, "output.slice.{d}.trellis", .{sl0}) catch "output.slice.0.trellis";
    res.lm_head_sliced_exl3 = wm.contains("output.slice.0.trellis") or wm.contains(out_probe);
    var ebuf: [64]u8 = undefined;
    const emb_probe = std.fmt.bufPrint(&ebuf, "tok_embeddings.slice.{d}.trellis", .{sl0}) catch "tok_embeddings.slice.0.trellis";
    res.embed_sliced_exl3 = wm.contains("tok_embeddings.slice.0.trellis") or wm.contains(emb_probe);
    res.embed_mxfp8 = wm.contains("tok_embeddings.weight_scale");
    res.has_exl3_trunk = wm.contains("layers.0.attention.wq.trellis") or wm.contains("output.trellis");

    var kbuf: [96]u8 = undefined;
    var kbuf2: [96]u8 = undefined;
    const required_mtp = [_][]const u8{
        "mtp_norm.weight",
        "mtp_norm_e.weight",
        "mtp_norm_h.weight",
        "mtp_layers.0.attention_norm.weight",
        "mtp_layers.0.ffn_norm.weight",
        "mtp_layers.0.gate.weight",
        "mtp_layers.0.routed_expert_norm.weight",
    };
    var mtp_ok = wm.contains("mtp_linear.weight") or wm.contains("mtp_linear.trellis");
    if (mtp_ok) {
        for (required_mtp) |key| {
            if (!wm.contains(key)) {
                mtp_ok = false;
                break;
            }
        }
        if (cfg.mtp) |mc| {
            if (mc.shortcut_moe and !wm.contains("mtp_layers.0.shortcut_moe_pre_norm.weight")) {
                mtp_ok = false;
            }
        }
    }
    res.mtp_compatible = mtp_ok;
    try @import("expert_scan.zig").validate(a, io, dir, root_obj, cfg, tp, &res);

    // Check whether all Sparse MQA (*) layers have complete DSA indexer weights in the manifest.
    var all_idx = false;
    var idx_count: usize = 0;
    for (cfg.layers) |spec| {
        if (spec.mixer == .sparse_mqa) {
            idx_count += 1;
            const p_wk = std.fmt.bufPrint(&kbuf, "layers.{d}.attention.indexer.wk.weight", .{spec.ckpt_index}) catch break;
            const p_wq1 = std.fmt.bufPrint(&kbuf2, "layers.{d}.attention.indexer.wq_b.weight", .{spec.ckpt_index}) catch break;
            var kbuf3: [96]u8 = undefined;
            const p_wq2 = std.fmt.bufPrint(&kbuf3, "layers.{d}.attention.indexer.wq_b.trellis", .{spec.ckpt_index}) catch break;
            if (!wm.contains(p_wk) or (!wm.contains(p_wq1) and !wm.contains(p_wq2))) {
                all_idx = false;
                break;
            }
            all_idx = true;
        }
    }
    res.has_dsa_indexer = (idx_count > 0) and all_idx;
    res.mtp_has_dsa_indexer = mtp_ok and wm.contains("mtp_layers.0.attention.indexer.wk.weight") and
        (wm.contains("mtp_layers.0.attention.indexer.wq_b.weight") or wm.contains("mtp_layers.0.attention.indexer.wq_b.trellis"));
    return res;
}

/// Checks `consolidated.safetensors.index.json` before allocation to confirm whether every required MTP tensor exists.
/// Prevents null-pointer launches on Flash checkpoints that omit `mtp_layers.0.shortcut_moe_pre_norm.weight`.
pub fn checkMtpIndexCompatible(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const idx_path = std.fs.path.join(a, &.{ dir, "consolidated.safetensors.index.json" }) catch return false;
    defer a.free(idx_path);
    const idx_text = std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(64 << 20)) catch return false;
    defer a.free(idx_text);
    const parsed = std.json.parseFromSlice(std.json.Value, a, idx_text, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const wm_val = parsed.value.object.get("weight_map") orelse return false;
    if (wm_val != .object) return false;
    const wm = wm_val.object;
    const required = [_][]const u8{
        "mtp_linear.weight",
        "mtp_norm.weight",
        "mtp_norm_e.weight",
        "mtp_norm_h.weight",
        "mtp_layers.0.attention_norm.weight",
        "mtp_layers.0.ffn_norm.weight",
        "mtp_layers.0.shortcut_moe_pre_norm.weight",
        "mtp_layers.0.gate.weight",
        "mtp_layers.0.routed_expert_norm.weight",
    };
    for (required) |key| {
        if (!wm.contains(key)) return false;
    }
    return true;
}

const K3MaskTable = struct {
    map: std.StringHashMapUnmanaged([]u8) = .empty,

    fn deinit(self: *K3MaskTable, a: std.mem.Allocator) void {
        var it = self.map.iterator();
        while (it.next()) |e| {
            a.free(e.key_ptr.*);
            a.free(e.value_ptr.*);
        }
        self.map.deinit(a);
    }

    fn loadFile(self: *K3MaskTable, a: std.mem.Allocator, io: std.Io, path: []const u8) !usize {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        var hdr_len_bytes: [8]u8 = undefined;
        if (try file.readPositionalAll(io, &hdr_len_bytes, 0) != 8) return error.BadSafetensors;
        const hdr_len: usize = @intCast(std.mem.readInt(u64, &hdr_len_bytes, .little));
        const hdr_buf = try a.alloc(u8, hdr_len);
        defer a.free(hdr_buf);
        if (try file.readPositionalAll(io, hdr_buf, 8) != hdr_len) return error.BadSafetensors;
        const data_base: u64 = 8 + hdr_len;
        const hdr_parsed = try std.json.parseFromSlice(std.json.Value, a, hdr_buf, .{});
        defer hdr_parsed.deinit();

        var loaded: usize = 0;
        var it = hdr_parsed.value.object.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (!std.mem.endsWith(u8, key, ".zero_col_mask")) continue;
            const base = key[0 .. key.len - ".zero_col_mask".len];
            const obj = entry.value_ptr.object;
            const offs = obj.get("data_offsets").?.array.items;
            const off0: u64 = @intCast(offs[0].integer);
            const off1: u64 = @intCast(offs[1].integer);
            const nbytes: usize = @intCast(off1 - off0);
            const buf = try a.alloc(u8, nbytes);
            errdefer a.free(buf);
            if (try file.readPositionalAll(io, buf, data_base + off0) != nbytes) return error.ShortRead;
            const kdup = try a.dupe(u8, base);
            errdefer a.free(kdup);
            try self.map.put(a, kdup, buf);
            loaded += 1;
        }
        return loaded;
    }
};

pub fn loadShards(eng: anytype, io: std.Io, dir: []const u8) !void {
    const idx_path = try std.fs.path.join(eng.a, &.{ dir, "consolidated.safetensors.index.json" });
    defer eng.a.free(idx_path);
    return loadShardsFromIndex(eng, io, dir, idx_path, null);
}

pub fn loadShardsFromIndex(eng: anytype, io: std.Io, dir: []const u8, index_path: []const u8, k3_masks_path: ?[]const u8) !void {
    var scan = try scanIndexOrManifest(eng.a, io, dir, index_path, k3_masks_path, &eng.cfg, eng.tp);
    defer scan.deinit(eng.a);
    return loadScanned(eng, io, dir, &scan);
}

pub fn loadScanned(eng: anytype, io: std.Io, dir: []const u8, scan: *const ManifestScan) !void {
    const k3_masks_path = scan.k3_masks_path;
    const idx_text = try std.Io.Dir.cwd().readFileAlloc(io, scan.index_path, eng.a, .limited(128 << 20));
    defer eng.a.free(idx_text);
    if (!std.mem.eql(u8, &scan.index_hash, &expert_scan.digest(idx_text))) return error.ManifestChanged;

    const parsed = try std.json.parseFromSlice(std.json.Value, eng.a, idx_text, .{});
    defer parsed.deinit();
    const wm = parsed.value.object.get("weight_map").?.object;

    var k3_masks: K3MaskTable = .{};
    defer k3_masks.deinit(eng.a);
    if (k3_masks_path) |mp| {
        const n_masks = try k3_masks.loadFile(eng.a, io, mp);
        std.debug.print("Loaded {d} K3 zero-column bitmasks from {s}\n", .{ n_masks, mp });
    }
    var k3_masked_experts: usize = 0;
    var k3_zeroed_cols: usize = 0;

    var shard_set: std.StringHashMapUnmanaged(void) = .empty;
    defer shard_set.deinit(eng.a);
    var it = wm.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* == .string) try shard_set.put(eng.a, e.value_ptr.string, {});
    }

    var stage: []u8 = &.{};
    defer if (stage.len > 0) eng.a.free(stage);
    var slice_scratch: std.ArrayList(u8) = .empty;
    defer slice_scratch.deinit(eng.a);
    var gpu_stage: CUdeviceptr = 0;
    var gpu_stage_cap: usize = 0;
    defer if (gpu_stage != 0) eng.cuda.free(gpu_stage);

    var sit = shard_set.keyIterator();
    while (sit.next()) |shard_name_ptr| {
        const shard_name = shard_name_ptr.*;
        const spath = if (std.fs.path.isAbsolute(shard_name))
            try eng.a.dupe(u8, shard_name)
        else
            try std.fs.path.join(eng.a, &.{ dir, shard_name });
        defer eng.a.free(spath);

        const file = try std.Io.Dir.cwd().openFile(io, spath, .{});
        defer file.close(io);

        var hdr_len_bytes: [8]u8 = undefined;
        if (try file.readPositionalAll(io, &hdr_len_bytes, 0) != 8) return error.BadSafetensors;
        const hdr_len: usize = @intCast(std.mem.readInt(u64, &hdr_len_bytes, .little));
        if (hdr_len == 0 or hdr_len > 128 << 20) return error.BadSafetensors;
        const hdr_buf = try eng.a.alloc(u8, hdr_len);
        defer eng.a.free(hdr_buf);
        if (try file.readPositionalAll(io, hdr_buf, 8) != hdr_len) return error.BadSafetensors;

        if (scan.headers.get(expert_scan.digest(shard_name))) |hash| {
            if (!std.mem.eql(u8, &hash, &expert_scan.digest(hdr_buf))) return error.ExpertHeaderChanged;
        }
        const data_base: u64 = 8 + hdr_len;
        const hdr_parsed = try std.json.parseFromSlice(std.json.Value, eng.a, hdr_buf, .{});
        defer hdr_parsed.deinit();

        var hit = hdr_parsed.value.object.iterator();
        while (hit.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            // Authoritative multi-root filter: load each key ONLY from the exact file selected in weight_map!
            const mapped = wm.get(name) orelse continue;
            if (mapped != .string or !std.mem.eql(u8, mapped.string, shard_name)) continue;

            const dest = eng.resolveTarget(name) orelse continue;

            const obj = entry.value_ptr.object;
            const offs = obj.get("data_offsets").?.array.items;
            const off0: u64 = @intCast(offs[0].integer);
            const off1: u64 = @intCast(offs[1].integer);
            const nbytes: usize = @intCast(off1 - off0);
            const dtype_str = obj.get("dtype").?.string;
            const elem_bytes: usize = if (std.mem.eql(u8, dtype_str, "F32") or std.mem.eql(u8, dtype_str, "I32") or std.mem.eql(u8, dtype_str, "U32"))
                4
            else if (std.mem.eql(u8, dtype_str, "BF16") or std.mem.eql(u8, dtype_str, "F16") or std.mem.eql(u8, dtype_str, "I16") or std.mem.eql(u8, dtype_str, "U16"))
                2
            else
                1;
            var shape_arr: [4]usize = .{ 1, 1, 1, 1 };
            const shape_items = obj.get("shape").?.array.items;
            const rank_n = @min(shape_items.len, shape_arr.len);
            for (0..rank_n) |si| shape_arr[si] = @intCast(shape_items[si].integer);

            if (stage.len < nbytes) {
                const new_stage = try eng.a.alloc(u8, nbytes);
                if (stage.len > 0) eng.a.free(stage);
                stage = new_stage;
            }
            if (try file.readPositionalAll(io, stage[0..nbytes], data_base + off0) != nbytes) {
                return error.ShortRead;
            }

            // Mia stores several uncompressed projections in FP16. Their
            // runtime consumers take BF16. Leave EXL3 suh/svh in FP16.
            if (dest == .alloc_into and std.mem.eql(u8, dtype_str, "F16")) {
                if (std.mem.endsWith(u8, name, ".router_biases")) return error.BadRouterBiasType;
                if (nbytes % 2 != 0) return error.BadTensorByteLen;
                for (std.mem.bytesAsSlice(u16, stage[0..nbytes])) |*word| {
                    word.* = try f16ToBf16(word.*);
                }
            }

            switch (dest) {
                .alloc_into => |at| {
                    const sliced = try tp_plan.sliceTensorBytes(
                        eng.a,
                        &slice_scratch,
                        stage[0..nbytes],
                        shape_arr[0..rank_n],
                        elem_bytes,
                        at.rule,
                        eng.tp,
                    );
                    const gpu = try eng.trackAlloc(sliced.bytes.len);
                    try eng.cuda.htod(gpu, sliced.bytes);
                    at.ptr.* = gpu;
                    if (at.rows_out) |ro| ro.* = @intCast(sliced.n);
                },
                .copy_at => |dst_ptr| try eng.cuda.htod(dst_ptr, stage[0..nbytes]),
                .checked_copy => |ct| {
                    if (!std.mem.eql(u8, dtype_str, ct.expected_dtype)) return error.BadExl3ExpertDtype;
                    if (nbytes != ct.expected_bytes) return error.BadExl3ExpertBytes;
                    try eng.cuda.htod(ct.dst, stage[0..nbytes]);
                    ct.counter.* += 1;
                },
                .quant_fp8 => |ft| {
                    const sliced = try tp_plan.sliceTensorBytes(
                        eng.a,
                        &slice_scratch,
                        stage[0..nbytes],
                        shape_arr[0..rank_n],
                        elem_bytes,
                        ft.rule,
                        eng.tp,
                    );
                    if (std.mem.eql(u8, dtype_str, "F8_E4M3")) {
                        // Native OCP MXFP8 overlay weight (paired with .weight_scale)
                        ft.ptr.w = try eng.trackAlloc(sliced.bytes.len);
                        try eng.cuda.htod(ft.ptr.w, sliced.bytes);
                        ft.ptr.kind = .mxfp8;
                    } else {
                        const N: i32 = @intCast(sliced.n);
                        const K: i32 = @intCast(sliced.k);
                        if (gpu_stage_cap < sliced.bytes.len) {
                            const new_gpu = try eng.cuda.alloc(sliced.bytes.len);
                            if (gpu_stage != 0) eng.cuda.free(gpu_stage);
                            gpu_stage = new_gpu;
                            gpu_stage_cap = sliced.bytes.len;
                        }
                        try eng.cuda.htod(gpu_stage, sliced.bytes);
                        ft.ptr.w = try eng.trackAlloc(@as(usize, @intCast(N)) * @as(usize, @intCast(K)));
                        ft.ptr.scale = try eng.trackAlloc(@as(usize, @intCast(N)) * 4);
                        ft.ptr.kind = .fp8;
                        var p_src = gpu_stage;
                        var p_dst = ft.ptr.w;
                        var p_sc = ft.ptr.scale;
                        var pn = N;
                        var pk = K;
                        var args = [_]?*anyopaque{ &p_src, &p_dst, &p_sc, &pn, &pk };
                        try eng.cuda.launch(eng.k.quantize_bf16_to_fp8, .{ @intCast(N), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                        try eng.cuda.sync();
                    }
                },
                .mxfp8_scale => |ft| {
                    if (!std.mem.eql(u8, dtype_str, "U8")) return error.BadMxfp8ScaleDtype;
                    const sliced = try tp_plan.sliceTensorBytes(
                        eng.a,
                        &slice_scratch,
                        stage[0..nbytes],
                        shape_arr[0..rank_n],
                        1,
                        ft.rule,
                        eng.tp,
                    );
                    ft.ptr.scale = try eng.trackAlloc(sliced.bytes.len);
                    try eng.cuda.htod(ft.ptr.scale, sliced.bytes);
                    ft.ptr.kind = .mxfp8;
                },
                .exl3_trellis => |ft| {
                    if (!std.mem.eql(u8, dtype_str, "I16")) return error.BadExl3TrellisDtype;
                    const sliced = try tp_plan.sliceExl3TrellisBytes(
                        eng.a,
                        &slice_scratch,
                        stage[0..nbytes],
                        shape_arr[0..rank_n],
                        ft.rule,
                        eng.tp,
                    );
                    ft.ptr.trellis = try eng.trackAlloc(sliced.bytes.len);
                    try eng.cuda.htod(ft.ptr.trellis, sliced.bytes);
                    if (sliced.k_bits == 5) {
                        if (sliced.n_tiles == 0 or sliced.k_tiles == 0 or sliced.n_tiles % 8 != 0 or
                            sliced.bytes.len != sliced.n_tiles * sliced.k_tiles * 160) return error.BadExl3TrellisBits;
                        var ptr = ft.ptr.trellis;
                        const n = sliced.n_tiles / 8 * sliced.k_tiles;
                        if (n > std.math.maxInt(i32)) return error.BadExl3TrellisBits;
                        var blocks: i32 = @intCast(n);
                        var args = [_]?*anyopaque{ &ptr, &blocks };
                        try eng.cuda.launch(eng.k.q12_pack5, .{ @intCast((n + 3) / 4), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
                        try eng.cuda.sync();
                    }
                    ft.ptr.k_bits = sliced.k_bits;
                    ft.ptr.kind = .exl3;
                },
                .exl3_suh => |ft| {
                    if (!std.mem.eql(u8, dtype_str, "F16")) return error.BadExl3ScaleDtype;
                    // suh has length K (input dim): slice on col_slice, replicated on row_slice.
                    const suh_rule: tp_plan.ShardRule = if (ft.rule == .col_slice) .row_slice else .replicated;
                    const sliced = try tp_plan.sliceTensorBytes(
                        eng.a,
                        &slice_scratch,
                        stage[0..nbytes],
                        shape_arr[0..rank_n],
                        2,
                        suh_rule,
                        eng.tp,
                    );
                    ft.ptr.suh = try eng.trackAlloc(sliced.bytes.len);
                    try eng.cuda.htod(ft.ptr.suh, sliced.bytes);
                    ft.ptr.kind = .exl3;
                },
                .exl3_svh => |ft| {
                    if (!std.mem.eql(u8, dtype_str, "F16")) return error.BadExl3ScaleDtype;
                    // svh has length N (output dim): slice on row_slice, replicated on col_slice.
                    const svh_rule: tp_plan.ShardRule = if (ft.rule == .row_slice) .row_slice else .replicated;
                    const sliced = try tp_plan.sliceTensorBytes(
                        eng.a,
                        &slice_scratch,
                        stage[0..nbytes],
                        shape_arr[0..rank_n],
                        2,
                        svh_rule,
                        eng.tp,
                    );
                    ft.ptr.svh = try eng.trackAlloc(sliced.bytes.len);
                    try eng.cuda.htod(ft.ptr.svh, sliced.bytes);
                    ft.ptr.kind = .exl3;
                },
                .exl3_mul1 => |lin| {
                    if (nbytes != 4 or !std.mem.eql(u8, dtype_str, "I32")) return error.BadExl3Mul1Magic;
                    const magic = std.mem.readInt(u32, stage[0..4], .little);
                    if (magic != tp_plan.EXL3_MUL1_MAGIC) return error.BadExl3Mul1Magic;
                    lin.mul1_count +|= 1;
                },
                .exl3_slice_copy => |sc| {
                    try eng.cuda.htod(sc.dst, stage[0..nbytes]);
                    sc.ptr.kind = .exl3;
                },
                .exl3_w2_suh => |ct| {
                    if (!std.mem.eql(u8, dtype_str, ct.expected_dtype)) return error.BadExl3ScaleDtype;
                    if (nbytes != ct.expected_bytes) return error.BadExl3ExpertBytes;
                    if (std.mem.endsWith(u8, name, ".suh")) {
                        const base = name[0 .. name.len - ".suh".len];
                        if (k3_masks.map.get(base)) |mask| {
                            const z = try tp_plan.applyK3ZeroColMask(stage[0..nbytes], mask);
                            if (z > 0) {
                                k3_masked_experts += 1;
                                k3_zeroed_cols += z;
                            }
                        }
                    }
                    try eng.cuda.htod(ct.dst, stage[0..nbytes]);
                    ct.counter.* += 1;
                },
                .exl3_w2_mul1 => |cnt_ptr| {
                    if (nbytes != 4 or !std.mem.eql(u8, dtype_str, "I32")) return error.BadExl3Mul1Magic;
                    const magic = std.mem.readInt(u32, stage[0..4], .little);
                    if (magic != tp_plan.EXL3_MUL1_MAGIC) return error.BadExl3Mul1Magic;
                    cnt_ptr.* += 1;
                },
            }
        }
    }
    if (k3_masked_experts > 0) {
        std.debug.print("Applied K3 zero-column masks: {d} experts masked, {d} dead columns zeroed in suh\n", .{
            k3_masked_experts, k3_zeroed_cols,
        });
    }
}

pub fn launchSampleTopp(
    eng: anytype,
    logits: CUdeviceptr,
    temps: []const f32,
    top_ps: []const f32,
    min_ps: []const f32,
    seeds: []const u64,
    out_ids: CUdeviceptr,
    B: i32,
) !void {
    const bu: usize = @intCast(B);
    try eng.cuda.htodAsync(eng.d_temps, std.mem.sliceAsBytes(temps[0..bu]), eng.stream);
    try eng.cuda.htodAsync(eng.d_top_ps, std.mem.sliceAsBytes(top_ps[0..bu]), eng.stream);
    try eng.cuda.htodAsync(eng.d_min_ps, std.mem.sliceAsBytes(min_ps[0..bu]), eng.stream);
    try eng.cuda.htodAsync(eng.d_seeds, std.mem.sliceAsBytes(seeds[0..bu]), eng.stream);
    var pl = logits;
    var pt = eng.d_temps;
    var ptp = eng.d_top_ps;
    var pmp = eng.d_min_ps;
    var psd = eng.d_seeds;
    var po = out_ids;
    var pb = B;
    var pv: i32 = @intCast(eng.cfg.vocab_size);
    var args = [_]?*anyopaque{ &pl, &pt, &ptp, &pmp, &psd, &po, &pb, &pv };
    try eng.cuda.launchOn(eng.stream, eng.k.sample_topp_bf16, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn bucketM(B: i32) i32 {
    if (B <= 32) return 32;
    if (B <= 64) return 64;
    if (B <= 128) return 128;
    if (B <= 256) return 256;
    if (B <= 512) return 512;
    if (B <= 1024) return 1024;
    if (B <= 2048) return 2048;
    return astra.gemmRows(B);
}

pub fn gemmFp8(eng: anytype, lin: Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, B: i32, N: i32, K: i32) !void {
    return gemmFp8Opt(eng, lin, x, y, B, N, K, false);
}

pub fn gemmFp8Reuse(eng: anytype, lin: Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, B: i32, N: i32, K: i32) !void {
    return gemmFp8Opt(eng, lin, x, y, B, N, K, true);
}

pub fn bucketMPrefill(B: i32) i32 {
    if (B <= 32) return 32;
    if (B <= 64) return 64;
    if (B <= 96) return 96;
    if (B <= 128) return 128;
    if (B <= 192) return 192;
    if (B <= 256) return 256;
    if (B <= 384) return 384;
    if (B <= 512) return 512;
    if (B <= 768) return 768;
    if (B <= 1024) return 1024;
    if (B <= 1536) return 1536;
    if (B <= 2048) return 2048;
    return astra.gemmRows(B);
}

pub fn exl3PrefillTileN(N: i32, K: i32, is_fp8: bool) i32 {
    if (N <= 0 or K <= 0) return 0;
    const elem_b: usize = if (is_fp8) 1 else 2;
    const max_nt_u: usize = (cublas_mod.DEQUANT_BYTES / (elem_b * 128 * @as(usize, @intCast(K)))) * 128;
    if (max_nt_u < 128) return 0;
    return @min(N, @as(i32, @intCast(max_nt_u)));
}

pub fn prepareFusedAmax(eng: anytype, out_ptr: CUdeviceptr, elems: i64) !CUdeviceptr {
    if (!eng.b1_fused_amax or !eng.is_prefill or eng.b1_unrot != 2) return 0;
    const clt = eng.blas() orelse return 0;
    try eng.cuda.zeroAsync(clt.d_amax, 4, eng.stream);
    clt.fp8_x_amax_ptr = out_ptr;
    clt.fp8_x_amax_elems = elems;
    return clt.d_amax;
}

pub fn prepareBranchFusedAmax(eng: anytype, out_ptr: CUdeviceptr, elems: i64) !CUdeviceptr {
    if (!eng.b1_fused_amax or !eng.is_prefill or eng.b1_unrot != 2 or eng.options.overlap == 0) return 0;
    const clt = eng.branch.clt orelse return 0;
    try eng.cuda.zeroAsync(clt.d_amax, 4, eng.stream);
    clt.fp8_x_amax_ptr = out_ptr;
    clt.fp8_x_amax_elems = elems;
    return clt.d_amax;
}

pub fn gemmW1Activated(eng: anytype, lin: Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, B: i32, N: i32, K: i32) !void {
    return gemmW1ActivatedOpt(eng, lin, null, x, y, B, N, K);
}

pub fn gemmW1ActivatedForW2(eng: anytype, lin: Fp8Linear, w2: Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, B: i32, N: i32, K: i32) !void {
    return gemmW1ActivatedOpt(eng, lin, w2, x, y, B, N, K);
}

fn gemmW1ActivatedOpt(eng: anytype, lin: Fp8Linear, next_w2: ?Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, B: i32, N: i32, K: i32) !void {
    if (eng.is_prefill and lin.kind == .exl3 and lin.n_slices <= 1 and B >= eng.exl3_prefill_min_b) {
        const fuse_to_fp8 = if (next_w2) |w2|
            (eng.b1_fused_act and eng.exl3_prefill_mode == 1 and eng.b1_unrot == 2 and
                eng.cache.slab != 0 and w2.kind == .exl3 and w2.n_slices <= 1 and
                (K & 127) == 0 and (N & 127) == 0 and
                exl3PrefillTileN(K, N, true) == K and exl3PrefillTileN(K, N, false) == K and eng.cache.canFusePair(w2.trellis, K, N, w2.k_bits))
        else
            false;
        return launchExl3Mat(eng, lin.trellis, lin.suh, lin.svh, lin.k_bits, x, y, B, N, K, N, true, false, fuse_to_fp8);
    }
    try gemmFp8(eng, lin, x, y, B, N, K);
    try clampedRelu2(eng, y, y, @as(i64, B) * N);
}

fn launchExl3Mat(
    eng: anytype,
    trellis: CUdeviceptr,
    suh: CUdeviceptr,
    svh: CUdeviceptr,
    k_bits: u8,
    x: CUdeviceptr,
    y: CUdeviceptr,
    B: i32,
    N: i32,
    K: i32,
    y_stride: i32,
    activate: bool,
    reuse_x: bool,
    fuse_act_to_fp8: bool,
) !void {
    // B1: EXL3 -> FP8 (mode=1) or BF16 (mode=2) one-shot tiled dequant + cuBLASLt + fused FWHT128 epilogue (prefill only).
    const t_exl3_0 = eng.profBegin();
    if (eng.is_prefill and eng.exl3_prefill_mode != 0 and B >= eng.exl3_prefill_min_b and
        B <= @as(i32, @intCast(MAX_PREFILL_CHUNK)) and y_stride == N and
        (N & 127) == 0 and (K & 127) == 0 and eng.blas() != null)
    {
        var clt = eng.blas().?;
        const is_fp8 = (eng.exl3_prefill_mode == 1);
        const n_tile = exl3PrefillTileN(N, K, is_fp8);
        if (n_tile >= 128 and clt.ensureDequantBuf(&eng.cuda)) {
            const m_pad: i32 = bucketMPrefill(B);
            // B1 Unrotated FP8 Weight Cache (TF_M5_B1_UNROT=1 per-row, =2 per-tensor zero-epilogue).
            if (is_fp8 and eng.b1_unrot != 0 and n_tile == N and eng.cache.slab != 0) {
                const bf16_nt = exl3PrefillTileN(N, K, false);
                if (bf16_nt >= 128) {
                    const use_tensor = (eng.b1_unrot == 2 and bf16_nt == N);
                    const scale_bytes: usize = if (use_tensor) 4 else @as(usize, @intCast(N)) * 4;
                    const cached = eng.cache.lookupScaled(trellis, N, K, k_bits, scale_bytes, clt.exl3_dequant_w);
                    if (cached.scale_ptr != 0) {
                        if (cached.fill) {
                            const dq_bf16 = switch (k_bits) {
                                3 => eng.k.exl3_dequant_k3_to_bf16,
                                4 => eng.k.exl3_dequant_k4_to_bf16,
                                5 => eng.k.exl3_dequant_k5_to_bf16,
                                6 => eng.k.exl3_dequant_k6_to_bf16,
                                8 => eng.k.exl3_dequant_k8_to_bf16,
                                else => return error.UnsupportedExl3Bits,
                            };
                            if (use_tensor) {
                                clt.fp8_x_amax_ptr = 0;
                                var ptr = trellis;
                                var pdq = clt.exl3_dequant_w;
                                var pn0: i32 = 0;
                                var pnt = N;
                                var pntot = N;
                                var pk = K;
                                var dargs = [_]?*anyopaque{ &ptr, &pdq, &pn0, &pnt, &pntot, &pk };
                                try eng.cuda.launchOn(eng.stream, dq_bf16, .{ @intCast(@divTrunc(K, 16)), @intCast(@divTrunc(N + 63, 64)), 1 }, .{ 128, 1, 1 }, 0, &dargs);
                                var psuh = suh;
                                var psvh = svh;
                                var uargs = [_]?*anyopaque{ &pdq, &psuh, &psvh, &pnt, &pk };
                                try eng.cuda.launchOn(eng.stream, eng.k.exl3_unrotate_bf16_inplace, .{ @intCast(@divTrunc(K, 128)), @intCast(@divTrunc(N, 128)), 1 }, .{ 256, 1, 1 }, 0, &uargs);
                                try eng.cuda.zeroAsync(clt.d_amax, 4, eng.stream);
                                var dam = clt.d_amax;
                                var tot: i64 = @as(i64, N) * K;
                                var aargs = [_]?*anyopaque{ &pdq, &dam, &tot };
                                const n8_w: u32 = @intCast(@divTrunc(tot, 8));
                                try eng.cuda.launchOn(eng.stream, eng.k.amax_bf16_tensor, .{ @min((n8_w + 255) / 256, 256), 1, 1 }, .{ 256, 1, 1 }, 0, &aargs);
                                var pdst = cached.ptr;
                                var psc = cached.scale_ptr;
                                var qargs = [_]?*anyopaque{ &pdq, &dam, &pdst, &psc, &pnt, &pnt, &pk };
                                try eng.cuda.launchOn(eng.stream, eng.k.quant_bf16_to_fp8_tensor, .{ @min((n8_w + 255) / 256, 2048), 1, 1 }, .{ 256, 1, 1 }, 0, &qargs);
                            } else {
                                var s0: i32 = 0;
                                while (s0 < N) : (s0 += bf16_nt) {
                                    const st: i32 = @min(bf16_nt, N - s0);
                                    var ptr = trellis;
                                    var pdq = clt.exl3_dequant_w;
                                    var ps0 = s0;
                                    var pst = st;
                                    var pntot = N;
                                    var pk = K;
                                    var dargs = [_]?*anyopaque{ &ptr, &pdq, &ps0, &pst, &pntot, &pk };
                                    try eng.cuda.launchOn(eng.stream, dq_bf16, .{ @intCast(@divTrunc(K, 16)), @intCast(@divTrunc(st + 63, 64)), 1 }, .{ 128, 1, 1 }, 0, &dargs);
                                    var psuh = suh;
                                    var psvh = svh + @as(usize, @intCast(s0)) * 2;
                                    var uargs = [_]?*anyopaque{ &pdq, &psuh, &psvh, &pst, &pk };
                                    try eng.cuda.launchOn(eng.stream, eng.k.exl3_unrotate_bf16_inplace, .{ @intCast(@divTrunc(K, 128)), @intCast(@divTrunc(st, 128)), 1 }, .{ 256, 1, 1 }, 0, &uargs);
                                    var pdst = cached.ptr + @as(usize, @intCast(s0)) * @as(usize, @intCast(K));
                                    var psc = cached.scale_ptr + @as(usize, @intCast(s0)) * 4;
                                    var qargs = [_]?*anyopaque{ &pdq, &pdst, &psc, &pst, &pst, &pk };
                                    try eng.cuda.launchOn(eng.stream, eng.k.quant_bf16_to_fp8_row, .{ @intCast(st), 1, 1 }, .{ 256, 1, 1 }, 0, &qargs);
                                }
                            }
                            eng.cache.commitScaled(trellis, N, K, k_bits, cached.ptr, cached.scale_ptr, scale_bytes);
                        }
                        const cur_mode: u8 = if (use_tensor) 2 else 1;
                        const prequant_hit = use_tensor and clt.fp8_x_unrot_mode == 2 and
                            clt.fp8_x_prequant_ptr == x and clt.fp8_x_prequant_m_pad == m_pad and clt.fp8_x_prequant_k == K;
                        if (prequant_hit) {
                            clt.fp8_x_prequant_ptr = 0;
                            clt.fp8_x_amax_ptr = 0;
                        } else if (!reuse_x or clt.fp8_x_unrot_mode != cur_mode) {
                            clt.fp8_x_prequant_ptr = 0;
                            if (use_tensor) {
                                var px = x;
                                var dam = clt.d_amax;
                                var tot: i64 = @as(i64, B) * K;
                                const amax_hit = (clt.fp8_x_amax_ptr == x and clt.fp8_x_amax_elems == tot);
                                clt.fp8_x_amax_ptr = 0;
                                if (!amax_hit) {
                                    try eng.cuda.zeroAsync(clt.d_amax, 4, eng.stream);
                                    var aargs = [_]?*anyopaque{ &px, &dam, &tot };
                                    const n8_x: u32 = @intCast(@divTrunc(tot, 8));
                                    try eng.cuda.launchOn(eng.stream, eng.k.amax_bf16_tensor, .{ @min((n8_x + 255) / 256, 256), 1, 1 }, .{ 256, 1, 1 }, 0, &aargs);
                                }
                                var pdst = clt.fp8_x;
                                var psc = clt.fp8_x_scale;
                                var pm = B;
                                var pmp = m_pad;
                                var pk = K;
                                var qargs = [_]?*anyopaque{ &px, &dam, &pdst, &psc, &pm, &pmp, &pk };
                                const n8_pad: u32 = @intCast(@divTrunc(@as(i64, m_pad) * K, 8));
                                try eng.cuda.launchOn(eng.stream, eng.k.quant_bf16_to_fp8_tensor, .{ @min((n8_pad + 255) / 256, 2048), 1, 1 }, .{ 256, 1, 1 }, 0, &qargs);
                            } else {
                                clt.fp8_x_amax_ptr = 0;
                                var px = x;
                                var pdst = clt.fp8_x;
                                var psc = clt.fp8_x_scale;
                                var pm = B;
                                var pmp = m_pad;
                                var pk = K;
                                var qargs = [_]?*anyopaque{ &px, &pdst, &psc, &pm, &pmp, &pk };
                                try eng.cuda.launchOn(eng.stream, eng.k.quant_bf16_to_fp8_row, .{ @intCast(m_pad), 1, 1 }, .{ 256, 1, 1 }, 0, &qargs);
                            }
                            clt.fp8_x_dirty_by_b1 = true;
                            clt.fp8_x_unrot_mode = cur_mode;
                        }
                        const ran = if (use_tensor)
                            clt.runFp8StridedScaledTuned(cached.ptr, y, cached.scale_ptr, clt.fp8_x_scale, @intCast(m_pad), @intCast(N), @intCast(K), @intCast(N), &eng.cuda, eng.stream) == 1
                        else
                            clt.runFp8Strided(cached.ptr, y, @intCast(m_pad), @intCast(N), @intCast(K), @intCast(N), eng.stream) == 1;
                        if (!ran) {
                            if (eng.tp.isDistributed()) return error.Exl3PrefillMatmulFailed;
                        } else {
                            if (use_tensor) {
                                if (activate) {
                                    if (fuse_act_to_fp8) {
                                        try eng.cuda.zeroAsync(clt.d_amax, 4, eng.stream);
                                        var px = y;
                                        var dam = clt.d_amax;
                                        var tot: i64 = @as(i64, B) * N;
                                        var aargs = [_]?*anyopaque{ &px, &dam, &tot };
                                        const n8_y: u32 = @intCast(@divTrunc(tot, 8));
                                        try eng.cuda.launchOn(eng.stream, eng.k.amax_bf16_pos, .{ @min((n8_y + 255) / 256, 256), 1, 1 }, .{ 256, 1, 1 }, 0, &aargs);
                                        var pdst = clt.fp8_x;
                                        var psc = clt.fp8_x_scale;
                                        var pm = B;
                                        var pmp = m_pad;
                                        var pn = N;
                                        var sc: f32 = eng.cfg.squared_relu_tanh_clamp_scale;
                                        var inv: f32 = 1.0 / sc;
                                        var fargs = [_]?*anyopaque{ &px, &dam, &pdst, &psc, &pm, &pmp, &pn, &sc, &inv };
                                        const n8_pad: u32 = @intCast(@divTrunc(@as(i64, m_pad) * N, 8));
                                        try eng.cuda.launchOn(eng.stream, eng.k.clamped_relu2_to_fp8, .{ @min((n8_pad + 255) / 256, 2048), 1, 1 }, .{ 256, 1, 1 }, 0, &fargs);
                                        clt.fp8_x_prequant_ptr = y;
                                        clt.fp8_x_prequant_m_pad = m_pad;
                                        clt.fp8_x_prequant_k = N;
                                        clt.fp8_x_dirty_by_b1 = true;
                                        clt.fp8_x_unrot_mode = 2;
                                        clt.fp8_x_amax_ptr = 0;
                                    } else {
                                        try clampedRelu2(eng, y, y, @as(i64, B) * N);
                                    }
                                }
                            } else {
                                var py = y;
                                var pws = cached.scale_ptr;
                                var pxs = clt.fp8_x_scale;
                                var pm = B;
                                var pn = N;
                                const gx: u32 = @intCast(@divTrunc(N + 2047, 2048));
                                if (activate) {
                                    var sc: f32 = eng.cfg.squared_relu_tanh_clamp_scale;
                                    var inv: f32 = 1.0 / sc;
                                    var eargs = [_]?*anyopaque{ &py, &pws, &pxs, &pm, &pn, &sc, &inv };
                                    try eng.cuda.launchOn(eng.stream, eng.k.epilogue_scale_relu2_bf16, .{ gx, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &eargs);
                                } else {
                                    var eargs = [_]?*anyopaque{ &py, &pws, &pxs, &pm, &pn };
                                    try eng.cuda.launchOn(eng.stream, eng.k.epilogue_scale_bf16, .{ gx, @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &eargs);
                                }
                            }
                            eng.profEnd(&eng.prof.exl3_b1_ns, t_exl3_0);
                            return;
                        }
                    }
                }
            }
            if (is_fp8) {
                clt.fp8_x_unrot_mode = 0;
                clt.fp8_x_prequant_ptr = 0;
                clt.fp8_x_amax_ptr = 0;
                if (K <= 15360) {
                    // Fused BF16 -> rotated smem FP16 -> dynamic per-row FP8 E4M3 (zero exl3_xh DRAM round-trip!).
                    var px = x;
                    var psuh = suh;
                    var pdst = clt.fp8_x;
                    var psc = clt.fp8_x_scale;
                    var pm = B;
                    var pmp = m_pad;
                    var pk = K;
                    var fargs = [_]?*anyopaque{ &px, &psuh, &pdst, &psc, &pm, &pmp, &pk };
                    const smem_bytes: u32 = @intCast(@as(usize, @intCast(K)) * 2);
                    try eng.cuda.launchOn(eng.stream, eng.k.exl3_rot_in_to_fp8_row, .{ @intCast(m_pad), 1, 1 }, .{ 256, 1, 1 }, smem_bytes, &fargs);
                } else {
                    // Fallback for K > 15360: 2-kernel path via exl3_xh.
                    var px = x;
                    var psuh = suh;
                    var pxh = eng.exl3_xh;
                    var pm = B;
                    var pk = K;
                    var rargs = [_]?*anyopaque{ &px, &psuh, &pxh, &pm, &pk };
                    try eng.cuda.launchOn(eng.stream, eng.k.exl3_rot_in_bf16, .{ @intCast(@divTrunc(K + 511, 512)), @intCast(B), 1 }, .{ 128, 1, 1 }, 0, &rargs);
                    var pqx = eng.exl3_xh;
                    var pdst = clt.fp8_x;
                    var psc = clt.fp8_x_scale;
                    var pmp = m_pad;
                    var qargs = [_]?*anyopaque{ &pqx, &pdst, &psc, &pm, &pmp, &pk };
                    try eng.cuda.launchOn(eng.stream, eng.k.quant_f16_to_fp8_row, .{ @intCast(m_pad), 1, 1 }, .{ 256, 1, 1 }, 0, &qargs);
                }
                clt.fp8_x_dirty_by_b1 = true;
            } else {
                // BF16 rotated input directly into exl3_xh for cuBLASLt BF16 (zero-pad tail rows to m_pad).
                var px = x;
                var psuh = suh;
                var pxh = eng.exl3_xh;
                var pm = B;
                var pk = K;
                var rargs = [_]?*anyopaque{ &px, &psuh, &pxh, &pm, &pk };
                try eng.cuda.launchOn(eng.stream, eng.k.exl3_rot_in_to_bf16, .{ @intCast(@divTrunc(K + 511, 512)), @intCast(B), 1 }, .{ 128, 1, 1 }, 0, &rargs);
                if (m_pad > B) {
                    const pad_off = @as(usize, @intCast(B)) * @as(usize, @intCast(K)) * 2;
                    const pad_bytes = @as(usize, @intCast(m_pad - B)) * @as(usize, @intCast(K)) * 2;
                    try eng.cuda.zeroAsync(eng.exl3_xh + pad_off, pad_bytes, eng.stream);
                }
            }
            const dq_fn = if (is_fp8) switch (k_bits) {
                3 => eng.k.exl3_dequant_k3_to_fp8,
                4 => eng.k.exl3_dequant_k4_to_fp8,
                5 => eng.k.exl3_dequant_k5_to_fp8,
                6 => eng.k.exl3_dequant_k6_to_fp8,
                8 => eng.k.exl3_dequant_k8_to_fp8,
                else => return error.UnsupportedExl3Bits,
            } else switch (k_bits) {
                3 => eng.k.exl3_dequant_k3_to_bf16,
                4 => eng.k.exl3_dequant_k4_to_bf16,
                5 => eng.k.exl3_dequant_k5_to_bf16,
                6 => eng.k.exl3_dequant_k6_to_bf16,
                8 => eng.k.exl3_dequant_k8_to_bf16,
                else => return error.UnsupportedExl3Bits,
            };
            var ok_all = true;
            var n0: i32 = 0;
            while (n0 < N) : (n0 += n_tile) {
                const nt: i32 = @min(n_tile, N - n0);
                var ptr = trellis;
                const cached = if (is_fp8 and n_tile == N)
                    eng.cache.lookup(trellis, N, K, k_bits, clt.exl3_dequant_w)
                else
                    astra.Tile{ .ptr = clt.exl3_dequant_w, .fill = true };
                var pw = cached.ptr;
                var pn0 = n0;
                var pnt = nt;
                var pntot = N;
                var pk = K;
                var dargs = [_]?*anyopaque{ &ptr, &pw, &pn0, &pnt, &pntot, &pk };
                if (cached.fill) {
                    try eng.cuda.launchOn(eng.stream, dq_fn, .{ @intCast(@divTrunc(K, 16)), @intCast(@divTrunc(nt + 63, 64)), 1 }, .{ 128, 1, 1 }, 0, &dargs);
                    if (pw != clt.exl3_dequant_w) eng.cache.commit(trellis, N, K, k_bits, pw);
                }
                const y_tile = y + @as(usize, @intCast(n0)) * 2;
                const ran = if (is_fp8)
                    clt.runFp8Strided(pw, y_tile, @intCast(m_pad), @intCast(nt), @intCast(K), @intCast(y_stride), eng.stream) == 1
                else
                    clt.runBf16Strided(clt.exl3_dequant_w, eng.exl3_xh, y_tile, @intCast(m_pad), @intCast(nt), @intCast(K), @intCast(y_stride), false, eng.stream);
                if (!ran) {
                    if (eng.tp.isDistributed()) {
                        std.debug.print("FATAL B1 cuBLASLt failure on rank {d} (mode={d}, B={d}, m_pad={d}, N={d}, n0={d}, nt={d}, K={d})\n", .{
                            eng.tp.rank, eng.exl3_prefill_mode, B, m_pad, N, n0, nt, K,
                        });
                        return error.Exl3PrefillMatmulFailed;
                    }
                    ok_all = false;
                    break;
                }
                var py = y;
                var psvh = svh;
                var pxs: CUdeviceptr = if (is_fp8) clt.fp8_x_scale else 0;
                var pm = B;
                var pys = y_stride;
                var eargs = [_]?*anyopaque{ &py, &psvh, &pxs, &pm, &pn0, &pnt, &pys };
                if (activate) {
                    var sc: f32 = eng.cfg.squared_relu_tanh_clamp_scale;
                    var inv: f32 = 1.0 / sc;
                    var rargs = eargs ++ [_]?*anyopaque{ &sc, &inv };
                    try eng.cuda.launchOn(eng.stream, eng.k.exl3_epilogue_fwht_relu2, .{ @intCast(@divTrunc(nt + 511, 512)), @intCast(B), 1 }, .{ 128, 1, 1 }, 0, &rargs);
                } else {
                    try eng.cuda.launchOn(eng.stream, eng.k.exl3_epilogue_fwht_bf16, .{ @intCast(@divTrunc(nt + 511, 512)), @intCast(B), 1 }, .{ 128, 1, 1 }, 0, &eargs);
                }
            }
            if (ok_all) {
                eng.profEnd(&eng.prof.exl3_b1_ns, t_exl3_0);
                return;
            }
        }
    }

    {
        var px = x;
        var psuh = suh;
        var pxh = eng.exl3_xh;
        var pm = B;
        var pk = K;
        var args = [_]?*anyopaque{ &px, &psuh, &pxh, &pm, &pk };
        try eng.cuda.launchOn(eng.stream, eng.k.exl3_rot_in_bf16, .{ @intCast(@divTrunc(K + 511, 512)), @intCast(B), 1 }, .{ 128, 1, 1 }, 0, &args);
    }
    const wide_verify = !eng.is_prefill and B > @as(i32, @intCast(MAX_DECODE_SLOTS)) and B <= @as(i32, @intCast(tp_plan.max_verify_rows));
    if ((B <= @as(i32, @intCast(MAX_DECODE_SLOTS)) or wide_verify) and eng.exl3_split_f32 != 0) {
        const nb: i32 = @divTrunc(N, 128);
        const sk: i32 = if (nb <= 4) 8 else if (nb <= 24) 4 else if (nb <= 48) 2 else 1;
        const kfn_sk = if (wide_verify and B > 16) switch (k_bits) {
            3 => eng.k.exl3_linear_sk24_k3,
            4 => eng.k.exl3_linear_sk24_k4,
            5 => eng.k.exl3_linear_sk24_k5,
            6 => eng.k.exl3_linear_sk24_k6,
            8 => eng.k.exl3_linear_sk24_k8,
            else => return error.UnsupportedExl3Bits,
        } else if (wide_verify) switch (k_bits) {
            3 => eng.k.exl3_linear_sk16_k3,
            4 => eng.k.exl3_linear_sk16_k4,
            5 => eng.k.exl3_linear_sk16_k5,
            6 => eng.k.exl3_linear_sk16_k6,
            8 => eng.k.exl3_linear_sk16_k8,
            else => return error.UnsupportedExl3Bits,
        } else switch (k_bits) {
            3 => eng.k.exl3_linear_sk_k3,
            4 => eng.k.exl3_linear_sk_k4,
            5 => eng.k.exl3_linear_sk_k5,
            6 => eng.k.exl3_linear_sk_k6,
            8 => eng.k.exl3_linear_sk_k8,
            else => return error.UnsupportedExl3Bits,
        };
        var pxh = eng.exl3_xh;
        var pt = trellis;
        var psvh = svh;
        var py = y;
        var pz = eng.exl3_split_f32;
        var pc = eng.exl3_counters;
        var pm = B;
        var pn = N;
        var pk = K;
        var pys = y_stride;
        var psk = sk;
        var args = [_]?*anyopaque{ &pxh, &pt, &psvh, &py, &pz, &pc, &pm, &pn, &pk, &pys, &psk };
        try eng.cuda.launchOn(eng.stream, kfn_sk, .{ @intCast(nb), @intCast(sk), 1 }, .{ 128, 1, 1 }, 0, &args);
        if (activate) try clampedRelu2(eng, y, y, @as(i64, B) * N);
        return;
    }
    const kfn = switch (k_bits) {
        3 => eng.k.exl3_linear_k3,
        4 => eng.k.exl3_linear_k4,
        5 => eng.k.exl3_linear_k5,
        6 => eng.k.exl3_linear_k6,
        8 => eng.k.exl3_linear_k8,
        else => return error.UnsupportedExl3Bits,
    };
    var pxh = eng.exl3_xh;
    var pt = trellis;
    var psvh = svh;
    var py = y;
    var pm = B;
    var pn = N;
    var pk = K;
    var pys = y_stride;
    var args = [_]?*anyopaque{ &pxh, &pt, &psvh, &py, &pm, &pn, &pk, &pys };
    try eng.cuda.launchOn(eng.stream, kfn, .{ @intCast(@divTrunc(N, 128)), @intCast(@divTrunc(B + 15, 16)), 1 }, .{ 128, 1, 1 }, 0, &args);
    if (activate) try clampedRelu2(eng, y, y, @as(i64, B) * N);
    eng.profEnd(&eng.prof.exl3_leg_ns, t_exl3_0);
}

fn gemmFp8Opt(eng: anytype, lin: Fp8Linear, x: CUdeviceptr, y: CUdeviceptr, B: i32, N: i32, K: i32, reuse_x: bool) !void {
    if (lin.kind == .exl3) {
        if (lin.n_slices <= 1) {
            return launchExl3Mat(eng, lin.trellis, lin.suh, lin.svh, lin.k_bits, x, y, B, N, K, N, false, reuse_x, false);
        }
        const sr: usize = lin.slice_rows;
        const k_u: usize = @intCast(K);
        const slice_trellis_bytes: usize = (k_u / 16) * (sr / 16) * (@as(usize, lin.k_bits) * 16) * 2;
        const slice_suh_bytes: usize = k_u * 2;
        const slice_svh_bytes: usize = sr * 2;
        for (0..lin.n_slices) |sl| {
            try launchExl3Mat(
                eng,
                lin.trellis + sl * slice_trellis_bytes,
                lin.suh + sl * slice_suh_bytes,
                lin.svh + sl * slice_svh_bytes,
                lin.k_bits,
                x,
                y + sl * sr * 2,
                B,
                @intCast(sr),
                K,
                N,
                false,
                reuse_x,
                false,
            );
        }
        return;
    }
    if (lin.kind == .mxfp8) {
        const t_mx0 = eng.profBegin();
        // Fast 100% lossless prefill path: one-shot tiled MXFP8 -> BF16 dequant + cuBLASLt BF16 (exact B, 96 MiB scratch).
        if (eng.is_prefill and eng.exl3_prefill_mode != 0 and B >= 32 and B <= @as(i32, @intCast(MAX_PREFILL_CHUNK)) and
            (N & 31) == 0 and (K & 31) == 0 and eng.blas() != null)
        {
            var clt = eng.blas().?;
            const max_nt_u: usize = (cublas_mod.DEQUANT_BYTES / (2 * 32 * @as(usize, @intCast(K)))) * 32;
            if (max_nt_u >= 32 and clt.ensureDequantBuf(&eng.cuda)) {
                const n_tile: i32 = @min(N, @as(i32, @intCast(max_nt_u)));
                var ok_mx = true;
                var n0: i32 = 0;
                while (n0 < N) : (n0 += n_tile) {
                    const nt: i32 = @min(n_tile, N - n0);
                    var pw = lin.w;
                    var psc = lin.scale;
                    var pdq = clt.exl3_dequant_w;
                    var pn0 = n0;
                    var pnt = nt;
                    var pntot = N;
                    var pk = K;
                    var dargs = [_]?*anyopaque{ &pw, &psc, &pdq, &pn0, &pnt, &pntot, &pk };
                    try eng.cuda.launchOn(eng.stream, eng.k.mxfp8_dequant_to_bf16, .{ @intCast(@divTrunc(K, 32)), @intCast(@divTrunc(nt + 7, 8)), 1 }, .{ 128, 1, 1 }, 0, &dargs);
                    const y_tile = y + @as(usize, @intCast(n0)) * 2;
                    if (!clt.runBf16StridedGeneral(clt.exl3_dequant_w, x, y_tile, @intCast(B), @intCast(nt), @intCast(K), @intCast(N), false, eng.stream)) {
                        ok_mx = false;
                        break;
                    }
                }
                if (ok_mx) {
                    eng.profEnd(&eng.prof.mxfp8_ns, t_mx0);
                    return;
                }
            }
        }
        var pw = lin.w;
        var psc = lin.scale;
        var px = x;
        var py = y;
        var pb = B;
        var pn = N;
        var pk = K;
        var args = [_]?*anyopaque{ &pw, &psc, &px, &py, &pb, &pn, &pk };
        try eng.cuda.launchOn(eng.stream, eng.k.mxfp8_gemm_bf16, .{ @intCast(@divTrunc(N + 3, 4)), @intCast(@divTrunc(B + 7, 8)), 1 }, .{ 128, 1, 1 }, 0, &args);
        eng.profEnd(&eng.prof.mxfp8_ns, t_mx0);
        return;
    }
    if (eng.is_prefill and B >= 16 and B <= @as(i32, @intCast(MAX_PREFILL_CHUNK)) and eng.blas() != null) {
        const m_pad: i32 = bucketM(B);
        var clt = eng.blas().?;
        if (!reuse_x or clt.fp8_x_dirty_by_b1) {
            var px = x;
            var pdst = clt.fp8_x;
            var psc = clt.fp8_x_scale;
            var pm = B;
            var pmp = m_pad;
            var pk = K;
            var args = [_]?*anyopaque{ &px, &pdst, &psc, &pm, &pmp, &pk };
            try eng.cuda.launchOn(eng.stream, eng.k.quant_x_fp8_row, .{ @intCast(m_pad), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
            clt.fp8_x_dirty_by_b1 = false;
            clt.fp8_x_unrot_mode = 0;
        }
        const rc = clt.runFp8(lin.w, lin.scale, y, @intCast(m_pad), @intCast(N), @intCast(K), eng.stream);
        if (rc == 1) {
            var py = y;
            var pws = lin.scale;
            var pxs = clt.fp8_x_scale;
            var pm = B;
            var pn = N;
            var args = [_]?*anyopaque{ &py, &pws, &pxs, &pm, &pn };
            const tot2: u32 = @intCast(@as(usize, @intCast(B)) * @as(usize, @intCast(@divTrunc(N, 2))));
            try eng.cuda.launchOn(eng.stream, eng.k.epilogue_scale_bf16_inplace, .{ (tot2 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
            return;
        }
    }
    var pw = lin.w;
    var psc = lin.scale;
    var px = x;
    var py = y;
    var pb = B;
    var pn = N;
    var pk = K;
    var args = [_]?*anyopaque{ &pw, &psc, &px, &py, &pb, &pn, &pk };
    try eng.cuda.launchOn(eng.stream, eng.k.fp8_gemm_n2, .{ @intCast(@divTrunc(N + 3, 4)), @intCast(@divTrunc(B + 7, 8)), 1 }, .{ 128, 1, 1 }, 0, &args);
}

// q9_mqa_body divides scoring among warps but preserves the complete
// online softmax order. Never use a forked or indexed layout implicitly.
pub fn launchMqaSmall(eng: anytype, heads: u32, rows: i32, args: []?*anyopaque) !void {
    const grid = [3]u32{ heads, @intCast(rows), 1 };
    if (rows <= 4) {
        try eng.cuda.launchOn(eng.stream, eng.k.q9_t256r128, grid, .{ 256, 1, 1 }, 0, args);
    } else if (rows <= 12) {
        try eng.cuda.launchOn(eng.stream, eng.k.q9_t128r64, grid, .{ 128, 1, 1 }, 0, args);
    } else if (rows <= 24) {
        try eng.cuda.launchOn(eng.stream, eng.k.q9_t128r32, grid, .{ 128, 1, 1 }, 0, args);
    } else {
        try eng.cuda.launchOn(eng.stream, eng.k.mqa_decode, grid, .{ 32, 1, 1 }, 0, args);
    }
}

pub fn gemmBf16(eng: anytype, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, B: i32, N: i32, K: i32) !void {
    const t0 = eng.profBegin();
    if (eng.is_prefill and B >= 16 and B <= @as(i32, @intCast(MAX_PREFILL_CHUNK)) and eng.blas() != null) {
        if (eng.blas().?.runBf16(w, x, y, @intCast(B), @intCast(N), @intCast(K), false, eng.stream)) {
            eng.profEnd(&eng.prof.bf16_gemm_ns, t0);
            return;
        }
    }
    var pw = w;
    var px = x;
    var py = y;
    var pb = B;
    var pn = N;
    var pk = K;
    var args = [_]?*anyopaque{ &pw, &px, &py, &pb, &pn, &pk };
    if (!eng.is_prefill and K == 5632 and B >= 1 and B <= tp_plan.max_verify_rows and (N == 20 or N == 60 or N == 128)) {
        try eng.cuda.launchOn(eng.stream, eng.k.q9_c1r1u6b, .{ @intCast(@divTrunc(N, 2)), @intCast(B), 1 }, .{ 64, 1, 1 }, 0, &args);
    } else {
        try eng.cuda.launchOn(eng.stream, eng.k.bf16_gemm_batch, .{ @intCast(@divTrunc(N + 3, 4)), @intCast(@divTrunc(B + 7, 8)), 1 }, .{ 128, 1, 1 }, 0, &args);
    }
    eng.profEnd(&eng.prof.bf16_gemm_ns, t0);
}

pub fn gemmF32(eng: anytype, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, B: i32, N: i32, K: i32) !void {
    const t0 = eng.profBegin();
    if (eng.is_prefill and B >= 16 and B <= @as(i32, @intCast(MAX_PREFILL_CHUNK)) and eng.blas() != null) {
        if (eng.blas().?.runBf16(w, x, y, @intCast(B), @intCast(N), @intCast(K), true, eng.stream)) {
            eng.profEnd(&eng.prof.bf16_gemm_ns, t0);
            return;
        }
    }
    var pw = w;
    var px = x;
    var py = y;
    var pb = B;
    var pn = N;
    var pk = K;
    var args = [_]?*anyopaque{ &pw, &px, &py, &pb, &pn, &pk };
    if (!eng.is_prefill and K == 5632 and B >= 1 and B <= tp_plan.max_verify_rows and (N == 8)) {
        try eng.cuda.launchOn(eng.stream, eng.k.q9_c1r1u6f, .{ @intCast(@divTrunc(N, 2)), @intCast(B), 1 }, .{ 64, 1, 1 }, 0, &args);
    } else if (!eng.is_prefill and K == 5632 and B >= 1 and B <= tp_plan.max_verify_rows and N == 512) {
        try eng.cuda.launchOn(eng.stream, eng.k.q9_c1r4u6f, .{ @intCast(@divTrunc(N, 4)), @intCast(@divTrunc(B + 3, 4)), 1 }, .{ 128, 1, 1 }, 0, &args);
    } else {
        try eng.cuda.launchOn(eng.stream, eng.k.bf16_gemm_batch_f32out, .{ @intCast(@divTrunc(N + 3, 4)), @intCast(@divTrunc(B + 7, 8)), 1 }, .{ 128, 1, 1 }, 0, &args);
    }
    eng.profEnd(&eng.prof.bf16_gemm_ns, t0);
}

pub fn wideReadNorm(eng: anytype, read_logit: CUdeviceptr, norm_w: CUdeviceptr, out: CUdeviceptr, B: i32) !void {
    var p_st = eng.streams;
    var p_rl = read_logit;
    var p_nw = norm_w;
    var p_out = out;
    var rows = B;
    var num_res: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var dim: i32 = @intCast(eng.cfg.dim);
    var eps: f32 = eng.cfg.norm_eps;
    if (eng.useWideBf16(B)) {
        var dam = try prepareFusedAmax(eng, out, @as(i64, B) * dim);
        var args = [_]?*anyopaque{ &p_st, &p_rl, &p_nw, &p_out, &rows, &num_res, &dim, &eps, &dam };
        return eng.cuda.launchOn(eng.stream, eng.k.wide_read_rms_norm_bf16, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    var args = [_]?*anyopaque{ &p_st, &p_rl, &p_nw, &p_out, &rows, &num_res, &dim, &eps };
    try eng.cuda.launchOn(eng.stream, eng.k.wide_read_rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn wideReadDualNorm(
    eng: anytype,
    rl0: CUdeviceptr,
    nw0: CUdeviceptr,
    out0: CUdeviceptr,
    rl1: CUdeviceptr,
    nw1: CUdeviceptr,
    out1: CUdeviceptr,
    B: i32,
) !void {
    var p_st = eng.streams;
    var p_rl0 = rl0;
    var p_nw0 = nw0;
    var p_o0 = out0;
    var p_rl1 = rl1;
    var p_nw1 = nw1;
    var p_o1 = out1;
    var rows = B;
    var num_res: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var dim: i32 = @intCast(eng.cfg.dim);
    var eps: f32 = eng.cfg.norm_eps;
    if (eng.useWideBf16(B)) {
        var dam0 = try prepareBranchFusedAmax(eng, out0, @as(i64, B) * dim);
        var dam1 = try prepareFusedAmax(eng, out1, @as(i64, B) * dim);
        var args = [_]?*anyopaque{ &p_st, &p_rl0, &p_nw0, &p_o0, &p_rl1, &p_nw1, &p_o1, &rows, &num_res, &dim, &eps, &dam0, &dam1 };
        return eng.cuda.launchOn(eng.stream, eng.k.wide_read_dual_rms_norm_bf16, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    var args = [_]?*anyopaque{ &p_st, &p_rl0, &p_nw0, &p_o0, &p_rl1, &p_nw1, &p_o1, &rows, &num_res, &dim, &eps };
    try eng.cuda.launchOn(eng.stream, eng.k.wide_read_dual_rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn wideWriteDualNorm(
    eng: anytype,
    sum_moe: bool,
    conn: WideConnWeights,
    rl0: CUdeviceptr,
    nw0: CUdeviceptr,
    out0: CUdeviceptr,
    rl1: CUdeviceptr,
    nw1: CUdeviceptr,
    out1: CUdeviceptr,
    B: i32,
) !void {
    var p_st = eng.streams;
    var p_rl0 = rl0;
    var p_nw0 = nw0;
    var p_o0 = out0;
    var p_rl1 = rl1;
    var p_nw1 = nw1;
    var p_o1 = out1;
    var rows = B;
    var update = eng.ffn_out;
    var write = conn.write_logit;
    var retention = conn.retention_logit;
    var mf: f32 = eng.cfg.wide_residual.max_forget;
    var eps: f32 = eng.cfg.norm_eps;
    const wbf16 = eng.useWideBf16(B);
    if (wbf16) {
        const elems = @as(i64, B) * @as(i64, @intCast(eng.cfg.dim));
        var dam0 = try prepareBranchFusedAmax(eng, out0, elems);
        var dam1 = try prepareFusedAmax(eng, out1, elems);
        if (sum_moe) {
            var shared = eng.tp_moe_buf;
            var routed = eng.routed_out;
            var fused = [_]?*anyopaque{ &p_st, &shared, &routed, &write, &retention, &p_rl0, &p_nw0, &p_o0, &p_rl1, &p_nw1, &p_o1, &rows, &mf, &eps, &dam0, &dam1 };
            return eng.cuda.launchOn(eng.stream, eng.k.wide_moe_dual_rms_norm_bf16, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &fused);
        }
        var args = [_]?*anyopaque{ &p_st, &update, &write, &retention, &p_rl0, &p_nw0, &p_o0, &p_rl1, &p_nw1, &p_o1, &rows, &mf, &eps, &dam0, &dam1 };
        return eng.cuda.launchOn(eng.stream, eng.k.wide_write_dual_rms_norm_bf16, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    if (sum_moe) {
        var shared = eng.tp_moe_buf;
        var routed = eng.routed_out;
        var fused = [_]?*anyopaque{ &p_st, &shared, &routed, &write, &retention, &p_rl0, &p_nw0, &p_o0, &p_rl1, &p_nw1, &p_o1, &rows, &mf, &eps };
        return eng.cuda.launchOn(eng.stream, eng.k.wide_moe_dual_rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &fused);
    }
    var args = [_]?*anyopaque{ &p_st, &update, &write, &retention, &p_rl0, &p_nw0, &p_o0, &p_rl1, &p_nw1, &p_o1, &rows, &mf, &eps };
    try eng.cuda.launchOn(eng.stream, eng.k.wide_write_dual_rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn wideWriteReadNorm(
    eng: anytype,
    update: CUdeviceptr,
    conn: WideConnWeights,
    read_logit: CUdeviceptr,
    norm_w: CUdeviceptr,
    out: CUdeviceptr,
    B: i32,
) !void {
    var p_st = eng.streams;
    var p_up = update;
    var p_wl = conn.write_logit;
    var p_rl = conn.retention_logit;
    var p_rd = read_logit;
    var p_nw = norm_w;
    var p_out = out;
    var rows = B;
    var num_res: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var dim: i32 = @intCast(eng.cfg.dim);
    var mf: f32 = eng.cfg.wide_residual.max_forget;
    var eps: f32 = eng.cfg.norm_eps;
    if (eng.useWideBf16(B)) {
        var dam = try prepareFusedAmax(eng, out, @as(i64, B) * dim);
        var args = [_]?*anyopaque{ &p_st, &p_up, &p_wl, &p_rl, &p_rd, &p_nw, &p_out, &rows, &num_res, &dim, &mf, &eps, &dam };
        return eng.cuda.launchOn(eng.stream, eng.k.wide_write_read_rms_norm_bf16, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    var args = [_]?*anyopaque{ &p_st, &p_up, &p_wl, &p_rl, &p_rd, &p_nw, &p_out, &rows, &num_res, &dim, &mf, &eps };
    try eng.cuda.launchOn(eng.stream, eng.k.wide_write_read_rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn wideWrite(eng: anytype, update: CUdeviceptr, conn: WideConnWeights, B: i32) !void {
    var p_st = eng.streams;
    var p_up = update;
    var p_wl = conn.write_logit;
    var p_rl = conn.retention_logit;
    var rows = B;
    var num_res: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var dim: i32 = @intCast(eng.cfg.dim);
    var mf: f32 = eng.cfg.wide_residual.max_forget;
    var args = [_]?*anyopaque{ &p_st, &p_up, &p_wl, &p_rl, &rows, &num_res, &dim, &mf };
    const total4: u32 = @intCast(@as(usize, @intCast(B)) * (eng.cfg.dim / 4));
    const kfn = if (eng.useWideBf16(B)) eng.k.wide_write_bf16 else eng.k.wide_write;
    try eng.cuda.launchOn(eng.stream, kfn, .{ (total4 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn clampedRelu2(eng: anytype, x: CUdeviceptr, out: CUdeviceptr, n: i64) !void {
    var px = x;
    var po = out;
    var pn = n;
    var sc: f32 = eng.cfg.squared_relu_tanh_clamp_scale;
    var inv: f32 = 1.0 / sc;
    var args = [_]?*anyopaque{ &px, &po, &pn, &sc, &inv };
    try eng.cuda.launchOn(eng.stream, eng.k.clamped_relu2, .{ @intCast(@divTrunc(n + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn launchLmHeadFullLogits(eng: anytype, x_ptr: CUdeviceptr, out_full_logits: CUdeviceptr, B: i32) !void {
    const dim: i32 = @intCast(eng.cfg.dim);
    if (!eng.tp.isDistributed()) {
        try gemmFp8(eng, eng.lm_head, x_ptr, out_full_logits, B, @intCast(eng.cfg.vocab_size), dim);
        return;
    }
    const loc_v: i32 = @intCast(eng.tp.localVocab(&eng.cfg));
    try gemmFp8(eng, eng.lm_head, x_ptr, eng.tp_logits_local, B, loc_v, dim);
    const local_elems: usize = @as(usize, @intCast(B)) * @as(usize, @intCast(loc_v));
    if (B == 1) {
        try eng.comm.allGatherBf16(&eng.cuda, eng.stream, eng.tp_logits_local, out_full_logits, local_elems);
    } else {
        try eng.comm.allGatherBf16(&eng.cuda, eng.stream, eng.tp_logits_local, eng.tp_logits_gathered, local_elems);
        var pg = eng.tp_logits_gathered;
        var po = out_full_logits;
        var pb = B;
        var plv = loc_v;
        var ptp: i32 = @intCast(eng.tp.size);
        var args = [_]?*anyopaque{ &pg, &po, &pb, &plv, &ptp };
        const tot: u32 = @intCast(@as(usize, @intCast(B)) * eng.cfg.vocab_size);
        try eng.cuda.launchOn(eng.stream, eng.k.tp_unstack_vocab, .{ (tot + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
}

/// Fast MXFP4 shortlist draft logits for lossless sampled MTP rejection sampling!
/// Non-shortlist vocab entries get -10000 (BF16 0xc61c -> exact q(y)=0), shortlist gets MXFP4 logits.
pub fn launchDraftLmHeadShortlistLogits(eng: anytype, x_ptr: CUdeviceptr, out_full_logits: CUdeviceptr, B: i32) !void {
    if (eng.draft_lm_w == 0 or eng.draft_lm_scale == 0 or eng.draft_lm_all_ids == 0 or eng.draft_lm_rows == 0) {
        return launchLmHeadFullLogits(eng, x_ptr, out_full_logits, B);
    }
    const dim: i32 = @intCast(eng.cfg.dim);
    const loc_n: i32 = @intCast(eng.draft_lm_rows);
    const num_parts: i32 = 128;
    {
        var pw = eng.draft_lm_w;
        var psc = eng.draft_lm_scale;
        var px = x_ptr;
        var po = if (eng.tp.isDistributed()) eng.tp_logits_local else eng.tp_logits_gathered;
        var pb = B;
        var pn = loc_n;
        var pk = dim;
        var pnp = num_parts;
        var args = [_]?*anyopaque{ &pw, &psc, &px, &po, &pb, &pn, &pk, &pnp };
        if (dim == 5632 and B == 4) {
            try eng.cuda.launchOn(eng.stream, eng.k.q21_s4, .{ @intCast(num_parts), 1, 1 }, .{ 512, 1, 1 }, 0, &args);
        } else {
            try eng.cuda.launchOn(eng.stream, eng.k.mxfp4_lm_head_logits, .{ @intCast(num_parts), @intCast(B), 1 }, .{ 128, 1, 1 }, 0, &args);
        }
    }
    const local_elems: usize = @as(usize, @intCast(B)) * @as(usize, @intCast(loc_n));
    if (eng.tp.isDistributed()) {
        try eng.comm.allGatherBf16(&eng.cuda, eng.stream, eng.tp_logits_local, eng.tp_logits_gathered, local_elems);
    }
    {
        var pdst = out_full_logits;
        var raw_neg: u16 = 0xc61c; // -10000.0f in BF16 (exp((-10000 - max)/T) = 0)
        var pn: i64 = @as(i64, B) * @as(i64, @intCast(eng.cfg.vocab_size));
        var args = [_]?*anyopaque{ &pdst, &raw_neg, &pn };
        const tot: u32 = @intCast(pn);
        try eng.cuda.launchOn(eng.stream, eng.k.fill_bf16, .{ (tot + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    {
        var pg = eng.tp_logits_gathered;
        var pids = eng.draft_lm_all_ids;
        var po = out_full_logits;
        var pb = B;
        var pln = loc_n;
        var ptp: i32 = @intCast(eng.tp.size);
        var pv: i32 = @intCast(eng.cfg.vocab_size);
        var args = [_]?*anyopaque{ &pg, &pids, &po, &pb, &pln, &ptp, &pv };
        const tot: u32 = @intCast(@as(usize, @intCast(B)) * @as(usize, @intCast(loc_n)) * eng.tp.size);
        try eng.cuda.launchOn(eng.stream, eng.k.scatter_shortlist_bf16, .{ (tot + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
}

const RouteView = struct {
    owner: ?*@import("cuda_engine.zig").Engine = null,
    cfg: config_mod.Config,
    tp: tp_plan.TpConfig,
    cuda: Cuda,
    k: Kernels,
    stream: cuda_api.CUstream,
    cache: *astra.WeightCache,
    clt: *cublas_mod.CublasLt,
    exl3_xh: CUdeviceptr,
    exl3_split_f32: CUdeviceptr = 0,
    exl3_counters: CUdeviceptr = 0,
    w1_hessians: CUdeviceptr = 0,
    cur_moe_idx: i32 = -1,
    is_prefill: bool = true,
    exl3_prefill_mode: u8,
    exl3_prefill_min_b: i32,
    moe_prefill_tile: u8,
    moe_mxfp8: bool = false,
    moe_ordered_all: bool = true,
    b1_unrot: u8 = 0,
    b1_fused_act: bool = false,
    b1_fused_amax: bool = false,
    prof: @import("cuda_engine.zig").PrefillProf = .{},
    latent_in: CUdeviceptr,
    latent_out_f32: CUdeviceptr,
    moe_inter: CUdeviceptr,
    moe_num_tiles: CUdeviceptr,
    moe_sorted_slot: CUdeviceptr,
    moe_sorted_tok: CUdeviceptr,
    moe_tile_cnt: CUdeviceptr,
    moe_tile_expert: CUdeviceptr,
    moe_tile_start: CUdeviceptr,
    router_logits: CUdeviceptr,
    shortcut_buf: CUdeviceptr,
    top_ids: CUdeviceptr,
    top_weights: CUdeviceptr,

    pub fn blas(v: *RouteView) ?*cublas_mod.CublasLt {
        return v.clt;
    }
    pub fn profBegin(v: *RouteView) u64 {
        const eng = v.owner orelse return 0;
        return eng.profBeginOn(v.stream);
    }

    pub fn profEnd(v: *RouteView, acc: *u64, t0: u64) void {
        const eng = v.owner orelse return;
        // The view expires before the GPU events complete. Keep the destination in Engine.
        const dest = &eng.layer_samples[eng.route_layer].routed;
        inline for (.{ "moe_prep_ns", "moe_w1_ns", "moe_w2_ns", "bf16_gemm_ns", "exl3_b1_ns", "exl3_leg_ns", "mxfp8_ns" }) |field| {
            if (acc == &@field(v.prof, field)) {
                eng.profEndOn(v.stream, &@field(dest, field), t0);
                return;
            }
        }
        unreachable;
    }
};

fn makeBranchView(self: anytype, clt_ptr: *cublas_mod.CublasLt, xh_ptr: CUdeviceptr) RouteView {
    return RouteView{
        .stream = self.branch.stream,
        .exl3_xh = xh_ptr,
        .clt = clt_ptr,
        .cache = &self.cache,
        .latent_in = self.latent_in,
        .latent_out_f32 = self.latent_out_f32,
        .moe_inter = self.moe_inter,
        .moe_num_tiles = self.moe_num_tiles,
        .moe_sorted_slot = self.moe_sorted_slot,
        .moe_sorted_tok = self.moe_sorted_tok,
        .moe_tile_cnt = self.moe_tile_cnt,
        .moe_tile_expert = self.moe_tile_expert,
        .moe_tile_start = self.moe_tile_start,
        .router_logits = self.router_logits,
        .shortcut_buf = self.shortcut_buf,
        .top_ids = self.top_ids,
        .top_weights = self.top_weights,
        .cfg = self.cfg,
        .tp = self.tp,
        .cuda = self.cuda,
        .k = self.k,
        .exl3_prefill_mode = self.exl3_prefill_mode,
        .exl3_prefill_min_b = self.exl3_prefill_min_b,
        .moe_prefill_tile = self.moe_prefill_tile,
        .moe_mxfp8 = self.moe_mxfp8,
        .moe_ordered_all = self.moe_ordered_all,
        .b1_unrot = self.b1_unrot,
        .b1_fused_act = self.b1_fused_act,
        .b1_fused_amax = self.b1_fused_amax,
    };
}

pub fn beginRouted(self: anytype, m: *const MoeWeights, B: i32, dim: i32) !void {
    try self.branch.fork(self);
    var view = makeBranchView(self, self.branch.clt.?, self.branch.xh);
    // A padded shared projection may extend into the compact output.
    // The independently allocated norm scratch is free until after all-reduce.
    const dst = if (bucketMPrefill(B) != B or bucketM(B) != B)
        self.latent_norm
    else
        self.tp_moe_buf + @as(usize, @intCast(B)) * @as(usize, @intCast(dim)) * 2;
    if (self.sample_routes and self.prof.active and self.prof.use_events) {
        if (self.route_layer >= self.layer_samples.len) return error.InvalidLayer;
        view.owner = self;
    }
    const start = view.profBegin();
    try recordRouted(&view, m, B, dim, dst);
    if (view.owner != null) self.profEndOn(view.stream, &self.layer_samples[self.route_layer].route_ns, start);
    if (self.capture_routes) try @import("score25.zig").capture(self, dst, B);
    try cuda_api.check(self.cuda.cuEventRecord(self.branch.done, self.branch.stream));
}

fn traceRoutes(self: anytype, B: i32) !void {
    const topk = self.cfg.moe.num_experts_per_tok;
    const assignments = try self.a.alloc(i32, @as(usize, @intCast(B)) * topk);
    defer self.a.free(assignments);
    try self.cuda.dtohAsync(std.mem.sliceAsBytes(assignments), self.top_ids, self.stream);
    try self.cuda.syncStream(self.stream);
    var counts: [512]u32 = @splat(0);
    const n = self.tp.localExperts(&self.cfg);
    for (assignments) |id| {
        if (id < 0) continue;
        if (id >= n) return error.BadExpertId;
        counts[@intCast(id)] += 1;
    }
    std.debug.print("[P6_ROUTES r={d} layer={d} off={d} B={d}] {any}\n", .{ self.tp.rank, self.route_layer, self.dsa_start, B, counts[0..n] });
}

fn recordRouted(self: anytype, m: *const MoeWeights, B: i32, dim: i32, latent_out_ptr: CUdeviceptr) !void {
    const E: i32 = @intCast(self.cfg.moe.num_experts);
    const loc_E: i32 = @intCast(self.tp.localExperts(&self.cfg));
    const topk: i32 = @intCast(self.cfg.moe.num_experts_per_tok);
    const hidden_e: i32 = @intCast(if (m.hidden_dim != 0) m.hidden_dim else self.cfg.moe.expert_hidden_dim);
    const latent: i32 = @intCast(self.cfg.moe.expert_latent_dim);
    try gemmF32(self, m.gate, self.shortcut_buf, self.router_logits, B, E, dim);
    {
        var pl = self.router_logits;
        var pb = m.router_biases;
        var pids = self.top_ids;
        var pwts = self.top_weights;
        var rows = B;
        var pe = E;
        var pk = topk;
        var psc: f32 = self.cfg.moe.routed_scale;
        var plogit: i32 = if (self.cfg.moe.router_bias_in_logit_space) 1 else 0;
        var args = [_]?*anyopaque{ &pl, &pb, &pids, &pwts, &rows, &pe, &pk, &psc, &plogit };
        try self.cuda.launchOn(self.stream, self.k.router_topk, .{ @intCast(B), 1, 1 }, .{ 32, 1, 1 }, 0, &args);
    }
    if (self.tp.isDistributed()) {
        var pids = self.top_ids;
        var pn: i32 = B * topk;
        var poff: i32 = @intCast(self.tp.expertOffset(&self.cfg));
        var ploc = loc_E;
        var pmap = m.local_map;
        var rargs = [_]?*anyopaque{ &pids, &pn, &poff, &ploc, &pmap };
        try self.cuda.launchOn(self.stream, self.k.tp_remap_experts, .{ @intCast(@divTrunc(pn + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &rargs);
    }
    try gemmFp8(self, m.down_proj, self.shortcut_buf, self.latent_in, B, latent, dim);
    if (self.w1_hessians != 0 and B >= 8 and self.cur_moe_idx >= 0) {
        const h_stride: usize = @as(usize, @intCast(latent)) * @as(usize, @intCast(latent)) * 4;
        var px = self.latent_in;
        var ph = self.w1_hessians + @as(usize, @intCast(self.cur_moe_idx)) * h_stride;
        var pB = B;
        var pk = latent;
        var hargs = [_]?*anyopaque{ &px, &ph, &pB, &pk };
        try self.cuda.launchOn(self.stream, self.k.accum_hessian_bf16, .{ @intCast(@divTrunc(latent, 16)), @intCast(@divTrunc(latent, 16)), 1 }, .{ 16, 16, 1 }, 0, &hargs);
    }
    if (m.w1_is_exl3) {
        const max_t: u32 = if (B >= 32)
            @intCast(@as(usize, @intCast(loc_E)) + (@as(usize, @intCast(B)) * @as(usize, @intCast(topk))) / 128 + 16)
        else
            @intCast(@min(@as(usize, @intCast(loc_E)), @as(usize, @intCast(B)) * @as(usize, @intCast(topk))));
        {
            const t_mp0 = self.profBegin();
            var pids = self.top_ids;
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var pB = B;
            var ptk = topk;
            var pe = loc_E;
            var args = [_]?*anyopaque{ &pids, &pst, &pss, &pte, &pts, &ptc, &pnt, &pB, &ptk, &pe };
            try self.cuda.launchOn(self.stream, self.k.moe_build_tiles, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
            self.profEnd(&self.prof.moe_prep_ns, t_mp0);
        }
        // Both projections and the input transform must agree on the packed layout.
        const packed_routes = self.is_prefill and self.moe_prefill_tile == 64 and B >= 32 and
            m.w1_k_bits == 3 and m.w2_is_exl3 and latent == 1536 and hidden_e == 7168;
        const use_p25_mxfp8 = packed_routes and self.moe_mxfp8;
        const routes_tot: usize = @as(usize, @intCast(B)) * @as(usize, @intCast(topk));
        const x_sf_ptr: CUdeviceptr = self.exl3_xh + ((routes_tot * 1536 + 255) & ~@as(usize, 255));
        const inter_sf_ptr: CUdeviceptr = self.moe_inter + ((routes_tot * 7168 + 255) & ~@as(usize, 255));
        // Per-expert input rotation: latent_in[B, latent] * w1_suh[e, latent] -> fwht128 -> exl3_xh.
        {
            const t_mr0 = self.profBegin();
            var px = self.latent_in;
            var psuh = m.w1_suh;
            var pids = self.top_ids;
            var pxh = self.exl3_xh;
            var ptot: i32 = B * topk;
            var ptk = topk;
            var pk = latent;
            var args = [_]?*anyopaque{ &px, &psuh, &pids, &pxh, &ptot, &ptk, &pk };
            if (use_p25_mxfp8) {
                var pst = self.moe_sorted_tok;
                var pte = self.moe_tile_expert;
                var pts = self.moe_tile_start;
                var ptc = self.moe_tile_cnt;
                var pnt = self.moe_num_tiles;
                var psf = x_sf_ptr;
                var mx_args = [_]?*anyopaque{ &px, &psuh, &pst, &pte, &pts, &ptc, &pnt, &pxh, &psf };
                try self.cuda.launchOn(self.stream, self.k.p25_rot_mxfp8, .{ 12, max_t, 1 }, .{ 256, 1, 1 }, 0, &mx_args);
            } else if (packed_routes) {
                var pst = self.moe_sorted_tok;
                var pte = self.moe_tile_expert;
                var pts = self.moe_tile_start;
                var ptc = self.moe_tile_cnt;
                var pnt = self.moe_num_tiles;
                var packed_args = [_]?*anyopaque{ &px, &psuh, &pst, &pte, &pts, &ptc, &pnt, &pxh };
                try self.cuda.launchOn(self.stream, self.k.p9_rot, .{ 12, max_t, 1 }, .{ 256, 1, 1 }, 0, &packed_args);
            } else {
                try self.cuda.launchOn(self.stream, self.k.exl3_moe_w1_rot_in, astra.routeGrid(latent, B * topk), .{ 128, 1, 1 }, 0, &args);
            }
            self.profEnd(&self.prof.moe_prep_ns, t_mr0);
        }
        // Grouped EXL3 (K=2 or K=3) W1 + Clamped ReLU^2 + FUSED EXL3 W2 rot_in directly into moe_inter!
        {
            const t_w10 = self.profBegin();
            if (use_p25_mxfp8) {
                var pxh = self.exl3_xh;
                var pxsf = x_sf_ptr;
                var pt = m.w1_trellis;
                var psvh = m.w1_svh;
                var pw2s = m.w2_suh;
                var pte = self.moe_tile_expert;
                var pts = self.moe_tile_start;
                var ptc = self.moe_tile_cnt;
                var pnt = self.moe_num_tiles;
                var po = self.moe_inter;
                var posf = inter_sf_ptr;
                var psc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
                var pinv: f32 = 1.0 / psc;
                var mx_args = [_]?*anyopaque{ &pxh, &pxsf, &pt, &psvh, &pw2s, &pte, &pts, &ptc, &pnt, &po, &posf, &psc, &pinv };
                try self.cuda.launchOn(self.stream, self.k.p25_w1_mxfp8, .{ 56, max_t, 1 }, .{ 256, 1, 1 }, 0, &mx_args);
            } else {
                var pxh = self.exl3_xh;
                var pt = m.w1_trellis;
                var psvh = m.w1_svh;
                var pw2s: CUdeviceptr = if (m.w2_is_exl3) m.w2_suh else 0;
                var pst = self.moe_sorted_tok;
                var pss = self.moe_sorted_slot;
                var pte = self.moe_tile_expert;
                var pts = self.moe_tile_start;
                var ptc = self.moe_tile_cnt;
                var pnt = self.moe_num_tiles;
                var po = self.moe_inter;
                var ptk = topk;
                var pn = hidden_e;
                var pk = latent;
                var psc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
                var pinv: f32 = 1.0 / psc;
                var args = [_]?*anyopaque{ &pxh, &pt, &psvh, &pw2s, &pst, &pss, &pte, &pts, &ptc, &pnt, &po, &ptk, &pn, &pk, &psc, &pinv };
                const w1_fn = if (packed_routes) self.k.p9_w1 else if (B >= 32) blk: {
                    if (self.is_prefill and self.moe_prefill_tile == 64) {
                        break :blk if (m.w1_k_bits == 2) self.k.exl3_moe_w1_k2_prefill_m64 else self.k.exl3_moe_w1_k3_prefill_m64;
                    } else if (self.is_prefill and self.moe_prefill_tile == 32) {
                        break :blk if (m.w1_k_bits == 2) self.k.exl3_moe_w1_k2_prefill_m32 else self.k.exl3_moe_w1_k3_prefill_m32;
                    }
                    break :blk if (m.w1_k_bits == 2) self.k.exl3_moe_w1_k2_prefill else self.k.exl3_moe_w1_k3_prefill;
                } else if (m.w1_k_bits == 2) self.k.exl3_moe_w1_k2_grouped_fused_rot else self.k.exl3_moe_w1_k3_grouped_fused_rot;
                try self.cuda.launchOn(self.stream, w1_fn, .{ @intCast(@divTrunc(hidden_e, 128)), max_t, 1 }, .{ 128, 1, 1 }, 0, &args);
            }
            self.profEnd(&self.prof.moe_w1_ns, t_w10);
        }
        if (m.w2_is_exl3) {
            if (B >= 32) {
                const t_w20 = self.profBegin();
                // Allocation reserves at least 32 * topk * 4 rows, including on the auxiliary stream.
                // Zero-atomic deterministic W2 across all prefill B (32..12288) using unused moe_inter tail (0 extra VRAM, 0 memset).
                const inter_used: usize = ((routes_tot * 7168 + 255) & ~@as(usize, 255)) + ((routes_tot * 56 * 4 + 255) & ~@as(usize, 255));
                const ord_active_vec = use_p25_mxfp8 and self.moe_ordered_all and topk <= 32 and latent == 1536;
                const ordered = ord_active_vec or (packed_routes and B <= 128);
                const ord_buf: CUdeviceptr = if (ord_active_vec) (self.moe_inter + inter_used) else self.latent_out_f32;
                if (!ord_active_vec) {
                    const route_rows = if (ordered) B * topk else B;
                    try self.cuda.zeroAsync(self.latent_out_f32, @as(usize, @intCast(route_rows)) * @as(usize, @intCast(latent)) * 4, self.stream);
                }
                var ptk = topk;
                var pn = latent;
                if (use_p25_mxfp8) {
                    var px = self.moe_inter;
                    var pxsf = inter_sf_ptr;
                    var pt = m.w2_trellis;
                    var psvh = m.w2_svh;
                    var pst = self.moe_sorted_tok;
                    var pss = self.moe_sorted_slot;
                    var pte = self.moe_tile_expert;
                    var pts = self.moe_tile_start;
                    var ptc = self.moe_tile_cnt;
                    var pnt = self.moe_num_tiles;
                    var pwts = self.top_weights;
                    var po = ord_buf;
                    var mx_args = [_]?*anyopaque{ &px, &pxsf, &pt, &psvh, &pst, &pss, &pte, &pts, &ptc, &pnt, &pwts, &po, &ptk };
                    const w2_mx_fn = if (ordered) self.k.p25_w2_mxfp8_ordered else self.k.p25_w2_mxfp8;
                    try self.cuda.launchOn(self.stream, w2_mx_fn, .{ 12, max_t, 1 }, .{ 256, 1, 1 }, 0, &mx_args);
                } else {
                    var px = self.moe_inter;
                    var pt = m.w2_trellis;
                    var psvh = m.w2_svh;
                    var pst = self.moe_sorted_tok;
                    var pss = self.moe_sorted_slot;
                    var pte = self.moe_tile_expert;
                    var pts = self.moe_tile_start;
                    var ptc = self.moe_tile_cnt;
                    var pnt = self.moe_num_tiles;
                    var pwts = self.top_weights;
                    var po = self.latent_out_f32;
                    var pk = hidden_e;
                    var args = [_]?*anyopaque{ &px, &pt, &psvh, &pst, &pss, &pte, &pts, &ptc, &pnt, &pwts, &po, &ptk, &pn, &pk };
                    const w2_fn = if (ordered) self.k.ordered_w2 else if (packed_routes) self.k.p9_w2 else if (self.is_prefill and self.moe_prefill_tile == 64)
                        self.k.exl3_moe_w2_k3_prefill_m64
                    else if (self.is_prefill and self.moe_prefill_tile == 32)
                        self.k.exl3_moe_w2_k3_prefill_m32
                    else
                        self.k.exl3_moe_w2_k3_tc;
                    try self.cuda.launchOn(self.stream, w2_fn, .{ @intCast(@divTrunc(latent, 128)), max_t, 1 }, .{ 128, 1, 1 }, 0, &args);
                }
                var pin = ord_buf;
                var po2 = latent_out_ptr;
                var pn2: i64 = @as(i64, B) * latent;
                if (ord_active_vec) {
                    var pids = self.top_ids;
                    var pB = B;
                    var rargs = [_]?*anyopaque{ &pin, &pids, &po2, &pB, &ptk, &pn };
                    try self.cuda.launchOn(self.stream, self.k.ordered_reduce_active_vec, .{ @intCast(B), 1, 1 }, .{ 384, 1, 1 }, 0, &rargs);
                } else if (ordered) {
                    var rargs = [_]?*anyopaque{ &pin, &po2, &pn2, &ptk, &pn };
                    try self.cuda.launchOn(self.stream, self.k.ordered_reduce, .{ @intCast(@divTrunc(pn2 + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &rargs);
                } else {
                    var fargs = [_]?*anyopaque{ &pin, &po2, &pn2 };
                    try self.cuda.launchOn(self.stream, self.k.f32_to_bf16, .{ @intCast(@divTrunc(pn2 + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &fargs);
                }
                self.profEnd(&self.prof.moe_w2_ns, t_w20);
            } else {
                var px = self.moe_inter;
                var pt = m.w2_trellis;
                var psvh = m.w2_svh;
                var pst = self.moe_sorted_tok;
                var pss = self.moe_sorted_slot;
                var pte = self.moe_tile_expert;
                var pts = self.moe_tile_start;
                var ptc = self.moe_tile_cnt;
                var pnt = self.moe_num_tiles;
                var pwts = self.top_weights;
                var po = self.latent_out_f32;
                var ptk = topk;
                var pn = latent;
                var pk = hidden_e;
                var args = [_]?*anyopaque{ &px, &pt, &psvh, &pst, &pss, &pte, &pts, &ptc, &pnt, &pwts, &po, &ptk, &pn, &pk };
                try self.cuda.launchOn(self.stream, self.k.exl3_moe_w2_k3_grouped_sk2, .{ @intCast(@divTrunc(latent, 128)), 4, max_t }, .{ 128, 1, 1 }, 0, &args);
                var ppart = self.latent_out_f32;
                var pids = self.top_ids;
                var po2 = latent_out_ptr;
                var pB = B;
                var psk: i32 = 4;
                var rargs = [_]?*anyopaque{ &ppart, &pids, &po2, &pB, &ptk, &pn, &psk };
                try self.cuda.launchOn(self.stream, self.k.moe_reduce_slots_f32_to_bf16, .{ @intCast(@divTrunc(latent + 255, 256)), @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &rargs);
            }
        } else {
            try self.cuda.zeroAsync(self.latent_out_f32, @as(usize, @intCast(B)) * @as(usize, @intCast(latent)) * 4, self.stream);
            var px = self.moe_inter;
            var pc = m.w2_codes;
            var ps = m.w2_scales;
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var pwts = self.top_weights;
            var po = self.latent_out_f32;
            var ptk = topk;
            var pn = latent;
            var pk = hidden_e;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &pst, &pss, &pte, &pts, &ptc, &pnt, &pwts, &po, &ptk, &pn, &pk };
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w2_tc, .{ @intCast(@divTrunc(latent + 63, 64)), max_t, 1 }, .{ 512, 1, 1 }, 0, &args);
            var pin = self.latent_out_f32;
            var po2 = latent_out_ptr;
            var pn2: i64 = @as(i64, B) * latent;
            var fargs = [_]?*anyopaque{ &pin, &po2, &pn2 };
            try self.cuda.launchOn(self.stream, self.k.f32_to_bf16, .{ @intCast(@divTrunc(pn2 + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &fargs);
        }
    } else if (B >= 32) {
        const max_t: u32 = @intCast(@as(usize, @intCast(loc_E)) + (@as(usize, @intCast(B)) * @as(usize, @intCast(topk))) / 128 + 16);
        {
            var pids = self.top_ids;
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var pB = B;
            var ptk = topk;
            var pe = loc_E;
            var args = [_]?*anyopaque{ &pids, &pst, &pss, &pte, &pts, &ptc, &pnt, &pB, &ptk, &pe };
            try self.cuda.launchOn(self.stream, self.k.moe_build_tiles, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
        }
        // Q44 fast-path: 181-TFLOPS Blackwell native MXFP8xMXFP4 Tensor Core prefill (2x faster than BF16 MMA!)
        const use_q44_mxfp8 = !m.w2_is_exl3 and self.moe_mxfp8 and self.moe_ordered_all and
            latent == 1536 and (@rem(hidden_e, 128) == 0) and hidden_e <= 7168 and topk <= 32 and self.exl3_xh != 0;
        if (use_q44_mxfp8) {
            const routes_tot: usize = @as(usize, @intCast(B)) * @as(usize, @intCast(topk));
            const x_e4m3_ptr: CUdeviceptr = self.exl3_xh;
            const x_sf_ptr: CUdeviceptr = x_e4m3_ptr + ((@as(usize, @intCast(B)) * 1536 + 255) & ~@as(usize, 255));
            const h_u: usize = @intCast(hidden_e);
            const h128: usize = h_u >> 7;
            const inter_e4m3_bytes: usize = (routes_tot * h_u + 255) & ~@as(usize, 255);
            const inter_sf_ptr: CUdeviceptr = self.moe_inter + inter_e4m3_bytes;
            const inter_sf_bytes: usize = (routes_tot * h128 * 4 + 255) & ~@as(usize, 255);
            const ord_buf: CUdeviceptr = self.moe_inter + inter_e4m3_bytes + inter_sf_bytes;
            // Verify ord_buf fits inside moe_inter (routes_tot * 7168 * 2):
            // worst case h=7168: 7168 + 224 + 6144 = 13536 <= 14336! Always fits!
            {
                var px = self.latent_in;
                var poe = x_e4m3_ptr;
                var pos = x_sf_ptr;
                var pB = B;
                var pk = latent;
                var qargs = [_]?*anyopaque{ &px, &poe, &pos, &pB, &pk };
                try self.cuda.launchOn(self.stream, self.k.q44_quant_mxfp8, .{ 12, @intCast(@divTrunc(B + 7, 8)), 1 }, .{ 256, 1, 1 }, 0, &qargs);
            }
            {
                var px = x_e4m3_ptr;
                var pxs = x_sf_ptr;
                var pc = m.w1_codes;
                var ps = m.w1_scales;
                var pst = self.moe_sorted_tok;
                var pte = self.moe_tile_expert;
                var pts = self.moe_tile_start;
                var ptc = self.moe_tile_cnt;
                var pnt = self.moe_num_tiles;
                var poe = self.moe_inter;
                var pos = inter_sf_ptr;
                var pn = hidden_e;
                var pk = latent;
                var psc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
                var pinv: f32 = 1.0 / psc;
                var w1args = [_]?*anyopaque{ &px, &pxs, &pc, &ps, &pst, &pte, &pts, &ptc, &pnt, &poe, &pos, &pn, &pk, &psc, &pinv };
                try self.cuda.launchOn(self.stream, self.k.q44_mxfp4_w1_mxfp8_tc, .{ @intCast(@divTrunc(hidden_e, 128)), max_t, 1 }, .{ 256, 1, 1 }, 0, &w1args);
            }
            {
                var px = self.moe_inter;
                var pxs = inter_sf_ptr;
                var pc = m.w2_codes;
                var ps = m.w2_scales;
                var pst = self.moe_sorted_tok;
                var pss = self.moe_sorted_slot;
                var pte = self.moe_tile_expert;
                var pts = self.moe_tile_start;
                var ptc = self.moe_tile_cnt;
                var pnt = self.moe_num_tiles;
                var pwts = self.top_weights;
                var po = ord_buf;
                var ptk = topk;
                var pn = latent;
                var pk = hidden_e;
                var w2args = [_]?*anyopaque{ &px, &pxs, &pc, &ps, &pst, &pss, &pte, &pts, &ptc, &pnt, &pwts, &po, &ptk, &pn, &pk };
                try self.cuda.launchOn(self.stream, self.k.q44_mxfp4_w2_mxfp8_tc_ordered, .{ 12, max_t, 1 }, .{ 256, 1, 1 }, 0, &w2args);
            }
            {
                var pin = ord_buf;
                var pids = self.top_ids;
                var po2 = latent_out_ptr;
                var pB = B;
                var ptk = topk;
                var pn = latent;
                var rargs = [_]?*anyopaque{ &pin, &pids, &po2, &pB, &ptk, &pn };
                try self.cuda.launchOn(self.stream, self.k.ordered_reduce_active_vec, .{ @intCast(B), 1, 1 }, .{ 384, 1, 1 }, 0, &rargs);
            }
            return;
        }
        {
            var px = self.latent_in;
            var pc = m.w1_codes;
            var ps = m.w1_scales;
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var po = self.moe_inter;
            var ptk = topk;
            var pn = hidden_e;
            var pk = latent;
            var psc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
            var pinv: f32 = 1.0 / psc;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &pst, &pss, &pte, &pts, &ptc, &pnt, &po, &ptk, &pn, &pk, &psc, &pinv };
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w1_tc, .{ @intCast(@divTrunc(hidden_e + 63, 64)), max_t, 1 }, .{ 512, 1, 1 }, 0, &args);
        }
        try self.cuda.zeroAsync(self.latent_out_f32, @as(usize, @intCast(B)) * @as(usize, @intCast(latent)) * 4, self.stream);
        if (m.w2_is_exl3) {
            {
                var pmi = self.moe_inter;
                var psuh = m.w2_suh;
                var pids = self.top_ids;
                var ptot: i32 = B * topk;
                var pk = hidden_e;
                var args = [_]?*anyopaque{ &pmi, &psuh, &pids, &ptot, &pk };
                try self.cuda.launchOn(self.stream, self.k.exl3_moe_w2_rot_in_inplace, astra.routeGrid(hidden_e, B * topk), .{ 128, 1, 1 }, 0, &args);
            }
            {
                var px = self.moe_inter;
                var pt = m.w2_trellis;
                var psvh = m.w2_svh;
                var pst = self.moe_sorted_tok;
                var pss = self.moe_sorted_slot;
                var pte = self.moe_tile_expert;
                var pts = self.moe_tile_start;
                var ptc = self.moe_tile_cnt;
                var pnt = self.moe_num_tiles;
                var pwts = self.top_weights;
                var po = self.latent_out_f32;
                var ptk = topk;
                var pn = latent;
                var pk = hidden_e;
                var args = [_]?*anyopaque{ &px, &pt, &psvh, &pst, &pss, &pte, &pts, &ptc, &pnt, &pwts, &po, &ptk, &pn, &pk };
                const w2_fn = if (self.is_prefill and self.moe_prefill_tile == 64)
                    self.k.exl3_moe_w2_k3_prefill_m64
                else if (self.is_prefill and self.moe_prefill_tile == 32)
                    self.k.exl3_moe_w2_k3_prefill_m32
                else
                    self.k.exl3_moe_w2_k3_tc;
                try self.cuda.launchOn(self.stream, w2_fn, .{ @intCast(@divTrunc(latent, 128)), max_t, 1 }, .{ 128, 1, 1 }, 0, &args);
            }
        } else {
            const routes_tot: usize = @as(usize, @intCast(B)) * @as(usize, @intCast(topk));
            const inter_used: usize = (routes_tot * @as(usize, @intCast(hidden_e)) * 2 + 255) & ~@as(usize, 255);
            const ord_fits_inter = self.moe_ordered_all and topk <= 32 and latent == 1536 and
                (@as(usize, @intCast(hidden_e)) * 2 + @as(usize, @intCast(latent)) * 4 + 256) <= @as(usize, self.cfg.moe.expert_hidden_dim) * 2;
            const ord_fits_lat = self.moe_ordered_all and topk <= 32 and latent == 1536 and B <= 128;
            if (ord_fits_inter or ord_fits_lat) {
                const ord_buf: CUdeviceptr = if (ord_fits_inter) (self.moe_inter + inter_used) else self.latent_out_f32;
                var px = self.moe_inter;
                var pc = m.w2_codes;
                var ps = m.w2_scales;
                var pst = self.moe_sorted_tok;
                var pss = self.moe_sorted_slot;
                var pte = self.moe_tile_expert;
                var pts = self.moe_tile_start;
                var ptc = self.moe_tile_cnt;
                var pnt = self.moe_num_tiles;
                var pwts = self.top_weights;
                var po = ord_buf;
                var ptk = topk;
                var pn = latent;
                var pk = hidden_e;
                var args = [_]?*anyopaque{ &px, &pc, &ps, &pst, &pss, &pte, &pts, &ptc, &pnt, &pwts, &po, &ptk, &pn, &pk };
                try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w2_tc_ordered, .{ @intCast(@divTrunc(latent + 63, 64)), max_t, 1 }, .{ 512, 1, 1 }, 0, &args);
                var ppart = ord_buf;
                var pids = self.top_ids;
                var po2 = latent_out_ptr;
                var pB2 = B;
                var ptk2 = topk;
                var pn2 = latent;
                var psk: i32 = 1;
                var rargs = [_]?*anyopaque{ &ppart, &pids, &po2, &pB2, &ptk2, &pn2, &psk };
                try self.cuda.launchOn(self.stream, self.k.moe_reduce_slots_f32_to_bf16, .{ @intCast(@divTrunc(latent + 255, 256)), @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &rargs);
                return;
            }
            var px = self.moe_inter;
            var pc = m.w2_codes;
            var ps = m.w2_scales;
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var pwts = self.top_weights;
            var po = self.latent_out_f32;
            var ptk = topk;
            var pn = latent;
            var pk = hidden_e;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &pst, &pss, &pte, &pts, &ptc, &pnt, &pwts, &po, &ptk, &pn, &pk };
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w2_tc, .{ @intCast(@divTrunc(latent + 63, 64)), max_t, 1 }, .{ 512, 1, 1 }, 0, &args);
        }
        {
            var pin = self.latent_out_f32;
            var po = latent_out_ptr;
            var pn: i64 = @as(i64, B) * latent;
            var args = [_]?*anyopaque{ &pin, &po, &pn };
            try self.cuda.launchOn(self.stream, self.k.f32_to_bf16, .{ @intCast(@divTrunc(pn + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
    } else if (!m.w2_is_exl3 and B >= 1 and B <= 31 and latent == 1536 and (@rem(hidden_e, 128) == 0) and hidden_e <= 4224) {
        // Q43 fast-path for pure compacted MXFP4 sparse layers (B=1..31):
        // Coalesced 204 GB/s W1 (plain BF16) + zero-atomic SK=4 W2 + specialized Q36 reduction!
        const max_t: u32 = @intCast(@min(@as(usize, @intCast(loc_E)), @as(usize, @intCast(B)) * @as(usize, @intCast(topk))));
        {
            var pids = self.top_ids;
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var pB = B;
            var ptk = topk;
            var pe = loc_E;
            var args = [_]?*anyopaque{ &pids, &pst, &pss, &pte, &pts, &ptc, &pnt, &pB, &ptk, &pe };
            try self.cuda.launchOn(self.stream, self.k.moe_build_tiles, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
        }
        {
            var px = self.latent_in;
            var pc = m.w1_codes;
            var ps = m.w1_scales;
            var psuh: CUdeviceptr = 0; // nullptr -> plain BF16 output, no EXL3 rotation!
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var po = self.moe_inter;
            var ptk = topk;
            var pn = hidden_e;
            var pk = latent;
            var psc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
            var pinv: f32 = 1.0 / psc;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &psuh, &pst, &pss, &pte, &pts, &ptc, &pnt, &po, &ptk, &pn, &pk, &psc, &pinv };
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w1_v3_fused_rot, .{ @intCast(@divTrunc(hidden_e, 128)), max_t, 1 }, .{ 256, 1, 1 }, 0, &args);
        }
        {
            var px = self.moe_inter;
            var pc = m.w2_codes;
            var ps = m.w2_scales;
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var pwts = self.top_weights;
            var po = self.latent_out_f32;
            var ptk = topk;
            var pn = latent;
            var pk = hidden_e;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &pst, &pss, &pte, &pts, &ptc, &pnt, &pwts, &po, &ptk, &pn, &pk };
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w2_v3_sk4, .{ @intCast(@divTrunc(latent, 128)), 4, max_t }, .{ 256, 1, 1 }, 0, &args);
        }
        {
            var ppart = self.latent_out_f32;
            var pids = self.top_ids;
            var po = latent_out_ptr;
            var pB = B;
            var ptk = topk;
            var pn = latent;
            var psk: i32 = 4;
            var args = [_]?*anyopaque{ &ppart, &pids, &po, &pB, &ptk, &pn, &psk };
            try self.cuda.launchOn(self.stream, self.k.moe_reduce_slots_f32_to_bf16, .{ @intCast(@divTrunc(latent + 255, 256)), @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &args);
        }
    } else if (B >= 2 and m.w2_is_exl3) {
        // Deduplicated multi-token grouped MoE (B = 2..31): reads each unique active expert ONCE!
        const max_t: u32 = @intCast(@min(@as(usize, @intCast(loc_E)), @as(usize, @intCast(B)) * @as(usize, @intCast(topk))));
        {
            var pids = self.top_ids;
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var pB = B;
            var ptk = topk;
            var pe = loc_E;
            var args = [_]?*anyopaque{ &pids, &pst, &pss, &pte, &pts, &ptc, &pnt, &pB, &ptk, &pe };
            try self.cuda.launchOn(self.stream, self.k.moe_build_tiles, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
        }
        if (latent == 1536 and (@rem(hidden_e, 128) == 0)) {
            // Fast-path sm_121a coalesced MXFP4 W1 + FUSED EXL3 W2 rot_in (eliminates 36 rot_in launches + 77 MB DRAM!).
            var px = self.latent_in;
            var pc = m.w1_codes;
            var ps = m.w1_scales;
            var psuh = m.w2_suh;
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var po = self.moe_inter;
            var ptk = topk;
            var pn = hidden_e;
            var pk = latent;
            var psc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
            var pinv: f32 = 1.0 / psc;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &psuh, &pst, &pss, &pte, &pts, &ptc, &pnt, &po, &ptk, &pn, &pk, &psc, &pinv };
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w1_v3_fused_rot, .{ @intCast(@divTrunc(hidden_e, 128)), max_t, 1 }, .{ 256, 1, 1 }, 0, &args);
        } else {
            {
                var px = self.latent_in;
                var pc = m.w1_codes;
                var ps = m.w1_scales;
                var pst = self.moe_sorted_tok;
                var pss = self.moe_sorted_slot;
                var pte = self.moe_tile_expert;
                var pts = self.moe_tile_start;
                var ptc = self.moe_tile_cnt;
                var pnt = self.moe_num_tiles;
                var po = self.moe_inter;
                var ptk = topk;
                var pn = hidden_e;
                var pk = latent;
                var psc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
                var pinv: f32 = 1.0 / psc;
                var args = [_]?*anyopaque{ &px, &pc, &ps, &pst, &pss, &pte, &pts, &ptc, &pnt, &po, &ptk, &pn, &pk, &psc, &pinv };
                try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w1_grouped_small, .{ @intCast(@divTrunc(hidden_e + 15, 16)), max_t, 1 }, .{ 128, 1, 1 }, 0, &args);
            }
            {
                var pmi = self.moe_inter;
                var psuh = m.w2_suh;
                var pids = self.top_ids;
                var ptot: i32 = B * topk;
                var pk = hidden_e;
                var args = [_]?*anyopaque{ &pmi, &psuh, &pids, &ptot, &pk };
                try self.cuda.launchOn(self.stream, self.k.exl3_moe_w2_rot_in_inplace, astra.routeGrid(hidden_e, B * topk), .{ 128, 1, 1 }, 0, &args);
            }
        }
        {
            var px = self.moe_inter;
            var pt = m.w2_trellis;
            var psvh = m.w2_svh;
            var pst = self.moe_sorted_tok;
            var pss = self.moe_sorted_slot;
            var pte = self.moe_tile_expert;
            var pts = self.moe_tile_start;
            var ptc = self.moe_tile_cnt;
            var pnt = self.moe_num_tiles;
            var pwts = self.top_weights;
            var po = self.latent_out_f32;
            var ptk = topk;
            var pn = latent;
            var pk = hidden_e;
            var args = [_]?*anyopaque{ &px, &pt, &psvh, &pst, &pss, &pte, &pts, &ptc, &pnt, &pwts, &po, &ptk, &pn, &pk };
            try self.cuda.launchOn(self.stream, self.k.exl3_moe_w2_k3_grouped_sk2, .{ @intCast(@divTrunc(latent, 128)), 4, max_t }, .{ 128, 1, 1 }, 0, &args);
        }
        {
            var ppart = self.latent_out_f32;
            var pids = self.top_ids;
            var po = latent_out_ptr;
            var pB = B;
            var ptk = topk;
            var pn = latent;
            var psk: i32 = 4;
            var args = [_]?*anyopaque{ &ppart, &pids, &po, &pB, &ptk, &pn, &psk };
            try self.cuda.launchOn(self.stream, self.k.moe_reduce_slots_f32_to_bf16, .{ @intCast(@divTrunc(latent + 255, 256)), @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &args);
        }
    } else {
        {
            var px = self.latent_in;
            var pc = m.w1_codes;
            var ps = m.w1_scales;
            var pids = self.top_ids;
            var po = self.moe_inter;
            var pB = B;
            var ptk = topk;
            var pn = hidden_e;
            var pk = latent;
            var psc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
            var pinv: f32 = 1.0 / psc;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &po, &pB, &ptk, &pn, &pk, &psc, &pinv };
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w1_vec, .{ @intCast(@divTrunc(hidden_e + 3, 4)), @intCast(topk), @intCast(B) }, .{ 128, 1, 1 }, 0, &args);
        }
        if (m.w2_is_exl3) {
            {
                var pmi = self.moe_inter;
                var psuh = m.w2_suh;
                var pids = self.top_ids;
                var ptot: i32 = B * topk;
                var pk = hidden_e;
                var args = [_]?*anyopaque{ &pmi, &psuh, &pids, &ptot, &pk };
                try self.cuda.launchOn(self.stream, self.k.exl3_moe_w2_rot_in_inplace, astra.routeGrid(hidden_e, B * topk), .{ 128, 1, 1 }, 0, &args);
            }
            {
                var px = self.moe_inter;
                var pt = m.w2_trellis;
                var psvh = m.w2_svh;
                var pids = self.top_ids;
                var pwts = self.top_weights;
                var po = self.latent_out_f32;
                var pB = B;
                var ptk = topk;
                var pn = latent;
                var pk = hidden_e;
                var args = [_]?*anyopaque{ &px, &pt, &psvh, &pids, &pwts, &po, &pB, &ptk, &pn, &pk };
                try self.cuda.launchOn(self.stream, self.k.exl3_moe_w2_k3_vec, .{ @intCast(@divTrunc(latent, 128)), 2, @intCast(B * topk) }, .{ 128, 1, 1 }, 0, &args);
            }
            {
                var ppart = self.latent_out_f32;
                var pids = self.top_ids;
                var po = latent_out_ptr;
                var pB = B;
                var ptk = topk;
                var pn = latent;
                var psk: i32 = 2;
                var args = [_]?*anyopaque{ &ppart, &pids, &po, &pB, &ptk, &pn, &psk };
                try self.cuda.launchOn(self.stream, self.k.moe_reduce_slots_f32_to_bf16, .{ @intCast(@divTrunc(latent + 255, 256)), @intCast(B), 1 }, .{ 256, 1, 1 }, 0, &args);
            }
        } else {
            var px = self.moe_inter;
            var pc = m.w2_codes;
            var ps = m.w2_scales;
            var pids = self.top_ids;
            var pwts = self.top_weights;
            var po = latent_out_ptr;
            var pB = B;
            var pn = latent;
            var pk = hidden_e;
            var ptk = topk;
            var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &pwts, &po, &pB, &pn, &pk, &ptk };
            try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w2_vec, .{ @intCast(@divTrunc(latent + 3, 4)), @intCast(B), 1 }, .{ 128, 1, 1 }, 0, &args);
        }
    }
}

pub fn recordMoeWeights(self: anytype, m: *const MoeWeights, B: i32, dim: i32) !void {
    return finishMoe(self, m, B, dim, false, false);
}

pub fn readyPairs(stride: usize, routed: usize) usize {
    if (stride <= routed or routed == 0 or stride % 64 != 0 or routed % 64 != 0) return 0;
    return stride - routed;
}

pub fn finishMoe(self: anytype, m: *const MoeWeights, B: i32, dim: i32, overlap: bool, defer_add: bool) !void {
    const loc_shared_h: i32 = @intCast(self.tp.localSharedHidden(&self.cfg));
    const latent: i32 = @intCast(self.cfg.moe.expert_latent_dim);

    // Contiguous layout inside `tp_moe_buf`: [shared_out (B*dim) | latent_out (B*latent)] -> 1 fused AllReduce!
    const shared_out_ptr: CUdeviceptr = self.tp_moe_buf;
    const latent_out_ptr: CUdeviceptr = self.tp_moe_buf + @as(usize, @intCast(B)) * @as(usize, @intCast(dim)) * 2;

    // Keep the fused partition whenever it uses FP8. Splitting changes both
    // the rank owning each block and, for B=512/1024, the latent precision.
    const do_ar2_ov = self.ar2_overlap and !self.usesFp8Reduction(@as(usize, @intCast(B)) * @as(usize, @intCast(dim + latent))) and overlap and self.tp.isDistributed() and self.cublas != null and bucketMPrefill(B) == B and bucketM(B) == B;
    if (do_ar2_ov) {
        // Overlap BF16 split AR2 with shared FFN and up_proj.
        //   1. branch.stream: shared_w1 + shared_w2  ||  self.stream: AR(latent_out)
        //   2. branch.stream: rms_norm + up_proj     ||  self.stream: AR(shared_out)
        // `self.stream` only runs AllReduce while `branch.stream` owns `self.cublas` exclusively,
        // preserving fused d_amax hits from `wideWriteReadNorm` and autotuned `b1_plans`.
        {
            const t_j0 = self.profBegin();
            try self.branch.join(self);
            self.profEnd(&self.prof.moe_join_ns, t_j0);
        }
        var view = makeBranchView(self, &self.cublas.?, self.exl3_xh);
        try self.branch.fork(self);
        try gemmW1ActivatedForW2(&view, m.shared_w1, m.shared_w2, self.ffn_in, self.dense_inter, B, loc_shared_h, dim);
        try gemmFp8(&view, m.shared_w2, self.dense_inter, shared_out_ptr, B, dim, loc_shared_h);
        try cuda_api.check(self.cuda.cuEventRecord(self.branch.done, self.branch.stream));
        {
            const t_ar20 = self.profBegin();
            try self.allReducePrefillBf16(latent_out_ptr, @as(usize, @intCast(B)) * @as(usize, @intCast(latent)));
            self.profEnd(&self.prof.nccl_ar2_ns, t_ar20);
        }
        {
            const t_j1 = self.profBegin();
            try self.branch.join(self);
            self.profEnd(&self.prof.moe_join_ns, t_j1);
        }
        try self.branch.fork(self);
        {
            var px = latent_out_ptr;
            var pw = m.expert_norm;
            var po = self.latent_norm;
            var rows = B;
            var pd = latent;
            var peps: f32 = self.cfg.norm_eps;
            var dam = try prepareFusedAmax(&view, self.latent_norm, @as(i64, B) * latent);
            var args = [_]?*anyopaque{ &px, &pw, &po, &rows, &pd, &peps, &dam };
            try view.cuda.launchOn(view.stream, view.k.rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
        }
        try gemmFp8(&view, m.up_proj, self.latent_norm, self.routed_out, B, dim, latent);
        try cuda_api.check(self.cuda.cuEventRecord(self.branch.done, self.branch.stream));
        {
            const t_ar21 = self.profBegin();
            try self.allReducePrefillBf16(shared_out_ptr, @as(usize, @intCast(B)) * @as(usize, @intCast(dim)));
            self.profEnd(&self.prof.nccl_ar2_ns, t_ar21);
        }
        {
            const t_j2 = self.profBegin();
            try self.branch.join(self);
            self.profEnd(&self.prof.moe_join_ns, t_j2);
        }
        if (defer_add) return;
        var pa = shared_out_ptr;
        var pb = self.routed_out;
        var po = self.ffn_out;
        var pn: i64 = @as(i64, B) * dim;
        var args = [_]?*anyopaque{ &pa, &pb, &po, &pn };
        try self.cuda.launchOn(self.stream, self.k.add_bf16, .{ @intCast(@divTrunc(pn + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        return;
    }

    const late = overlap and self.options.overlap == 3 and self.expert_pipeline != 0;
    const fused_elems: usize = @as(usize, @intCast(B)) * (@as(usize, @intCast(dim)) + @as(usize, @intCast(latent)));
    const stride = fused_elems / 2;
    const early = if (late and self.expert_pipeline == 2 and self.tp.isDistributed() and self.usesFp8Reduction(fused_elems))
        readyPairs(stride, @as(usize, @intCast(B)) * @as(usize, @intCast(latent)))
    else
        0;
    if (overlap and !late and (self.options.overlap == 2 or self.options.overlap == 3)) {
        const t_j0 = self.profBegin();
        try self.branch.join(self);
        self.profEnd(&self.prof.moe_join_ns, t_j0);
    }
    try gemmW1ActivatedForW2(self, m.shared_w1, m.shared_w2, self.ffn_in, self.dense_inter, B, loc_shared_h, dim);
    try gemmFp8(self, m.shared_w2, self.dense_inter, shared_out_ptr, B, dim, loc_shared_h);
    if (overlap) {
        if (early != 0) {
            const t_early = self.profBegin();
            try self.reduceFp8Pair(self.tp_moe_buf, stride, early);
            self.profEnd(&self.prof.nccl_ar2_ns, t_early);
        }
        if (late or self.options.overlap == 1 or self.options.overlap == 4) {
            const t_j0 = self.profBegin();
            try self.branch.join(self);
            self.profEnd(&self.prof.moe_join_ns, t_j0);
        }
        if (bucketMPrefill(B) != B or bucketM(B) != B) {
            const bytes = @as(usize, @intCast(B)) * @as(usize, @intCast(latent)) * 2;
            try self.cuda.dtodAsync(latent_out_ptr, self.latent_norm, bytes, self.stream);
        }
    } else {
        try recordRouted(self, m, B, dim, latent_out_ptr);
        if (self.options.trace != 0 and self.is_prefill and B >= 64 and m.w1_is_exl3) try traceRoutes(self, B);
    }
    if (self.tp.isDistributed()) {
        const t_ar20 = self.profBegin();
        if (early != 0) {
            try self.reduceFp8Pair(self.tp_moe_buf + 2 * early, stride, stride - early);
        } else {
            try self.allReducePrefillBf16(self.tp_moe_buf, fused_elems);
        }
        self.profEnd(&self.prof.nccl_ar2_ns, t_ar20);
    }
    {
        var px = latent_out_ptr;
        var pw = m.expert_norm;
        var po = self.latent_norm;
        var rows = B;
        var pd = latent;
        var peps: f32 = self.cfg.norm_eps;
        var dam = try prepareFusedAmax(self, self.latent_norm, @as(i64, B) * latent);
        var args = [_]?*anyopaque{ &px, &pw, &po, &rows, &pd, &peps, &dam };
        try self.cuda.launchOn(self.stream, self.k.rms_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 256 * 4, &args);
    }
    try gemmFp8(self, m.up_proj, self.latent_norm, self.routed_out, B, dim, latent);
    if (defer_add) return;
    var pa = shared_out_ptr;
    var pb = self.routed_out;
    var po = self.ffn_out;
    var pn: i64 = @as(i64, B) * dim;
    var args = [_]?*anyopaque{ &pa, &pb, &po, &pn };
    try self.cuda.launchOn(self.stream, self.k.add_bf16, .{ @intCast(@divTrunc(pn + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

/// Computes DSA Lightning Indexer projections, writes FP8 KV + indexer K cache, and optionally
/// scores + selects exact deterministic Top-K positions into `eng.dsa_topk_idx[B, topk]`.
/// Fully CUDA-Graph safe: when `run_topk` is true, kernels early-exit on GPU for any row with `pos < topk`.
pub fn recordDsaKvAndIndexer(
    eng: anytype,
    idx_w: *const DsaIndexerWeights,
    mp: *const MqaPool,
    x_ptr: CUdeviceptr,
    k_ptr: CUdeviceptr,
    v_ptr: CUdeviceptr,
    d_slots: CUdeviceptr,
    d_pos: CUdeviceptr,
    B: i32,
    dim: i32,
    hd: i32,
    run_topk: bool,
    single_slot: bool,
) !void {
    const idx_h: i32 = @intCast(eng.cfg.dsa.n_heads);
    const idx_d: i32 = @intCast(eng.cfg.dsa.head_dim);
    const idx_eps: f32 = eng.cfg.dsa.norm_eps;
    const ms: i32 = @intCast(eng.max_seq);
    const topk: i32 = @intCast(eng.cfg.dsa.topk);

    // 1. Always compute k_idx = k_norm(wk(x)) and write KV + k_idx into slot pools so the
    //    indexer K-cache is complete for every token before the sequence crosses `topk`.
    try gemmBf16(eng, idx_w.wk, x_ptr, eng.dsa_k_raw, B, idx_d, dim);
    {
        var px = eng.dsa_k_raw;
        var pw = idx_w.k_norm_w;
        var pb = idx_w.k_norm_b;
        var po = eng.dsa_k;
        var pr = B;
        var pd = idx_d;
        var peps = idx_eps;
        var dam: CUdeviceptr = 0;
        var args = [_]?*anyopaque{ &px, &pw, &pb, &po, &pr, &pd, &peps, &dam };
        try eng.cuda.launchOn(eng.stream, eng.k.layer_norm, .{ @intCast(B), 1, 1 }, .{ 128, 1, 1 }, 2 * 128 * 4, &args);
    }
    {
        var pk = k_ptr;
        var pv = v_ptr;
        var pki = eng.dsa_k;
        var pkc = mp.k_pool;
        var pks = mp.ks_pool;
        var pvc = mp.v_pool;
        var pvs = mp.vs_pool;
        var pkic = mp.k_idx_pool;
        var pkis = mp.ks_idx_pool;
        var psl = d_slots;
        var ppos = d_pos;
        var pB = B;
        var pms = ms;
        var phd = hd;
        var pid = idx_d;
        var args = [_]?*anyopaque{ &pk, &pv, &pki, &pkc, &pks, &pvc, &pvs, &pkic, &pkis, &psl, &ppos, &pB, &pms, &phd, &pid };
        try eng.cuda.launchOn(eng.stream, eng.k.kv_idx_write_fp8_batch, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    if (!run_topk) return;

    // 2. Compute q_idx = wq_b(q_input_norm(x)) [B, idx_h * idx_d] and w_idx = weights_proj(x) [B, idx_h].
    {
        var px = x_ptr;
        var pw = idx_w.q_input_norm_w;
        var pb = idx_w.q_input_norm_b;
        var po = eng.dsa_q_in;
        var pr = B;
        var pd = dim;
        var peps = idx_eps;
        var dam = try prepareFusedAmax(eng, eng.dsa_q_in, @as(i64, B) * dim);
        var args = [_]?*anyopaque{ &px, &pw, &pb, &po, &pr, &pd, &peps, &dam };
        try eng.cuda.launchOn(eng.stream, eng.k.layer_norm, .{ @intCast(B), 1, 1 }, .{ 256, 1, 1 }, 2 * 256 * 4, &args);
    }
    try gemmFp8(eng, idx_w.wq_b, eng.dsa_q_in, eng.dsa_q, B, idx_h * idx_d, dim);
    try gemmF32(eng, idx_w.weights_proj, x_ptr, eng.dsa_w, B, idx_h, dim);

    const tile: i32 = eng.options.tile;
    const eager = eng.is_prefill and single_slot and d_pos == eng.d_positions;
    // The owner-only path runs all tiles. Staged prefill and replicated MTP
    // have keys available on both ranks and can share the score calculation.
    var dsa_opts = eng.options;
    if (eng.kv_shard and mp != &eng.mtp.kv and d_slots != eng.stage_ids) dsa_opts.split_dsa = 0;
    const plan = astra.dsaPlan(dsa_opts, B, eng.dsa_start, eng.cfg.dsa.topk, eager);
    var r0: i32 = 0;
    while (r0 < B) : (r0 += tile) {
        const rc = @min(tile, B - r0);
        const limit = eng.dsa_start + @as(usize, @intCast(r0 + rc));
        if (eager and limit <= eng.cfg.dsa.topk) continue;
        if (r0 >= plan.first and !plan.owns(r0, eng.tp.rank)) continue;
        // The score kernels iterate in grid strides. No need to launch
        // empty blocks up to the full 256K allocation on a short prompt.
        const extent: u32 = if (eager) @intCast(@min(limit, eng.max_seq)) else eng.max_seq;
        const score_gx: u32 = @min((extent + 255) / 256, 512);
        {
            var pq = eng.dsa_q;
            var pw = eng.dsa_w;
            var pkic = mp.k_idx_pool;
            var pkis = mp.ks_idx_pool;
            var psl = d_slots;
            var ppos = d_pos;
            var psc = eng.dsa_scores;
            var pro = r0;
            var prc = rc;
            var pms = ms;
            var pnh = idx_h;
            var ptk = topk;
            var args = [_]?*anyopaque{ &pq, &pw, &pkic, &pkis, &psl, &ppos, &psc, &pro, &prc, &pms, &pnh, &ptk };
            if (eng.dsa_tc_fp8 and eng.is_prefill and single_slot and rc >= 8 and idx_h == 8 and idx_d == 128) {
                const tc_gx: u32 = @min((extent + 63) / 64, 256);
                if (extent >= 196608 and rc >= 32) {
                    try eng.cuda.launchOn(eng.stream, eng.k.q58_dsa_score_q32, .{ tc_gx, @intCast(@divTrunc(rc + 31, 32)), 1 }, .{ 256, 1, 1 }, 0, &args);
                } else if (rc >= 16) {
                    try eng.cuda.launchOn(eng.stream, eng.k.dsa_index_score_tc_fp8_q16, .{ tc_gx, @intCast(@divTrunc(rc + 15, 16)), 1 }, .{ 256, 1, 1 }, 0, &args);
                } else {
                    try eng.cuda.launchOn(eng.stream, eng.k.dsa_index_score_tc_fp8, .{ tc_gx, @intCast(@divTrunc(rc + 7, 8)), 1 }, .{ 256, 1, 1 }, 0, &args);
                }
            } else {
                const nq = scoreWidth(eng.dsa_nq, single_slot, rc, idx_h, idx_d);
                const kernel = switch (nq) {
                    2 => eng.k.dsa_index_score_fp8_nq2,
                    4 => eng.k.dsa_index_score_fp8_nq4,
                    else => eng.k.dsa_index_score_fp8,
                };
                try eng.cuda.launchOn(eng.stream, kernel, .{ score_gx, @intCast(@divTrunc(rc + nq - 1, nq)), 1 }, .{ 256, 1, 1 }, 0, &args);
            }
        }
        {
            var psc = eng.dsa_scores;
            var ppos = d_pos;
            var ptk_out = eng.dsa_topk_idx;
            var pro = r0;
            var prc = rc;
            var pms = ms;
            var ptk = topk;
            var args = [_]?*anyopaque{ &psc, &ppos, &ptk_out, &pro, &prc, &pms, &ptk };
            try eng.cuda.launchOn(eng.stream, eng.k.dsa_topk_select, .{ @intCast(rc), 1, 1 }, .{ 512, 1, 1 }, 0, &args);
        }
    }
    if (plan.half != 0) {
        const count = @as(usize, @intCast(plan.half)) * eng.cfg.dsa.topk;
        const skip = @as(usize, @intCast(plan.first)) * eng.cfg.dsa.topk * @sizeOf(i32);
        try eng.comm.gatherIndices(eng.stream, eng.dsa_topk_idx + skip, count);
    }
}

pub fn scoreWidth(nq: i32, single_slot: bool, rows: i32, heads: i32, dim: i32) i32 {
    if (!single_slot or rows <= 1 or heads != 8 or dim != 128) return 1;
    return if (nq == 2 or nq == 4) nq else 1;
}

fn f16ToBf16(bits: u16) !u16 {
    const value: f32 = @floatCast(@as(f16, @bitCast(bits)));
    if (!std.math.isFinite(value)) return error.NonFiniteWeight;
    const raw: u32 = @bitCast(value);
    return @intCast((raw + 0x7fff + ((raw >> 16) & 1)) >> 16);
}

test "Mia FP16 projection conversion rounds ties to even and rejects NaNs" {
    try std.testing.expectEqual(@as(u16, 0x3f80), try f16ToBf16(0x3c04));
    try std.testing.expectEqual(@as(u16, 0xbf82), try f16ToBf16(0xbc0c));
    try std.testing.expectEqual(@as(u16, 0x3380), try f16ToBf16(1));
    try std.testing.expectError(error.NonFiniteWeight, f16ToBf16(0x7e00));
}
