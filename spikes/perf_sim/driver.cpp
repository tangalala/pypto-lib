// Perf-Sim driver: runs a pypto-generated matmul kernel under __COSTMODEL and
// emits one machine-readable JSON line of cycle data.
//
// The kernel source is compiled into this translation unit via KERNEL_HEADER,
// so tile geometry is baked at compile time (pypto emits statically shaped tiles).
#include <pto/pto-inst.hpp>
#include <pto/common/constants.hpp>
#include <pto/costmodel/perf_sim/launch.hpp>

#include <cstdio>
#include <cstdlib>

#ifndef KERNEL_HEADER
#error "define KERNEL_HEADER=<path to generated kernel .cpp>"
#endif
#include KERNEL_HEADER

int main(int argc, char** argv)
{
    // argv: <npu_arch> <block_dim> <output_dir> <label>
    const uint32_t arch = argc > 1 ? static_cast<uint32_t>(atoi(argv[1])) : 2201u;
    const uint32_t blk = argc > 2 ? static_cast<uint32_t>(atoi(argv[2])) : 1u;
    const char* outdir = argc > 3 ? argv[3] : "./out";
    const char* label = argc > 4 ? argv[4] : "kernel";

    const size_t n = 4096 * 4096;
    float* a = static_cast<float*>(aligned_alloc(4096, n * sizeof(float)));
    float* b = static_cast<float*>(aligned_alloc(4096, n * sizeof(float)));
    float* c = static_cast<float*>(aligned_alloc(4096, n * sizeof(float)));
    if (!a || !b || !c) {
        fprintf(stderr, "alloc failed\n");
        return 2;
    }

    ::pto::perf_sim::GetCostModelCtx().npu_arch = arch;
    ::pto::perf_sim::GetConfig().output_dir = outdir;

    // Keep the human-readable report out of the machine-readable channel.
    FILE* saved = stdout;
    stdout = stderr;
    LAUNCH_KERNEL(matmul_tile, , (blk, nullptr, nullptr), a, b, c, (int64_t)0, (int64_t)0);
    stdout = saved;

    // Re-derive the summary the reporter already computed, and print it as JSON.
    auto report = ::pto::perf_sim::PerfSimReporter().Run("matmul_tile");
    auto rows = ::pto::perf_sim::PerfSimReporter::BuildPipelineSummary(report);
    const auto& aic = rows[0];
    const uint64_t total =
        (report.num_cores == 1) ? report.timeline.total_cycles : report.multi_timeline.total_cycles;

    printf("{\"label\":\"%s\",\"npu_arch\":%u,\"block_dim\":%u,\"num_cores\":%u,"
           "\"total_cycles\":%llu,\"instr_count\":%llu,"
           "\"scalar\":%llu,\"mte2_aic\":%llu,\"mte1\":%llu,\"cube\":%llu,\"fixp\":%llu,"
           "\"mte2_aiv\":%llu,\"vec\":%llu,\"mte3\":%llu,\"busy_sum\":%llu}\n",
           label, arch, blk, report.num_cores, (unsigned long long)total,
           (unsigned long long)report.instr_count, (unsigned long long)aic.scalar_cycles,
           (unsigned long long)aic.mte2_aic_cycles, (unsigned long long)aic.mte1_cycles,
           (unsigned long long)aic.cube_cycles, (unsigned long long)aic.fixp_cycles,
           (unsigned long long)aic.mte2_aiv_cycles, (unsigned long long)aic.vec_cycles,
           (unsigned long long)aic.mte3_cycles, (unsigned long long)aic.busy_cycles);
    return 0;
}
