#!/usr/bin/env python3
"""
Test script for autorange_profiling module.

This script tests the basic functionality of the autorange_profiling module
by profiling a simple PyTorch matrix multiplication.
"""

import sys

def test_import():
    """Test module import."""
    print("=" * 60)
    print("Test 1: Module Import")
    print("=" * 60)
    try:
        import autorange_profiling as arp
        print(f"✓ Module imported successfully")
        print(f"✓ Version: {arp.__version__}")
        return arp
    except ImportError as e:
        print(f"✗ Failed to import module: {e}")
        sys.exit(1)


def test_basic_profiling(arp):
    """Test basic profiling functionality."""
    print("\n" + "=" * 60)
    print("Test 2: Basic Profiling")
    print("=" * 60)

    try:
        # Import torch
        import torch
        print(f"✓ PyTorch imported: {torch.__version__}")
        print(f"✓ CUDA available: {torch.cuda.is_available()}")

        if not torch.cuda.is_available():
            print("✗ CUDA not available, skipping profiling test")
            return

        print(f"✓ CUDA device: {torch.cuda.get_device_name(0)}")

    except ImportError:
        print("✗ PyTorch not found, skipping profiling test")
        print("  Install with: pip install torch")
        return

    # Define test metrics

    # what are these?
    # 'sm__sass_l1tex_pipe_lsu_wavefronts_mem_shared.sum',
    # 'sm__sass_l1tex_pipe_lsu_wavefronts_mem_shared.max',

    metrics = [
        'sm__cycles_elapsed.max',
        'sm__cycles_elapsed.min',
        'sm__cycles_elapsed.avg',
        'sm__cycles_elapsed.sum',
        'sm__cycles_active.max',
        'sm__cycles_active.min',
        'sm__cycles_active.avg',
        'sm__cycles_active.sum',
        # memory read/write and hit rates
        # 'dram__bytes_read.sum',
        # 'dram__bytes_write.sum',
        # 'l1tex__t_sector_hit_rate.ratio',
        # 'lts__t_sector_hit_rate.ratio',
        # bank conflicts
        # 'l1tex__data_bank_conflicts_pipe_lsu.max',    
        # 'l1tex__data_bank_conflicts_pipe_lsu.avg',
        # 'l1tex__data_bank_conflicts_pipe_lsu_cmd_read.max',
        # 'l1tex__data_bank_conflicts_pipe_lsu_cmd_read.avg',
        # 'l1tex__data_bank_conflicts_pipe_lsu_cmd_write.max',
        # 'l1tex__data_bank_conflicts_pipe_lsu_cmd_write.avg',
        # 'l1tex__data_bank_conflicts_pipe_lsu_mem_global.max',
        # 'l1tex__data_bank_conflicts_pipe_lsu_mem_global.avg',
        # 'l1tex__data_bank_conflicts_pipe_lsu_mem_shared.max',
        # 'l1tex__data_bank_conflicts_pipe_lsu_mem_shared.avg',
        # Tensor pipeline metrics
        # 'sm__ops_path_tensor_src_bf16_dst_fp32.sum',
        # 'sm__ops_path_tensor_src_bf16_dst_fp32.max',

        # Stalled warp metrics
        # removed misc, membar, sleeping, selected, tex_throttle
        # 'smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio',
        # 'smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio',
        # 'smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio',
        # 'smsp__average_warps_issue_stalled_drain_per_issue_active.ratio',
        # 'smsp__average_warps_issue_stalled_imc_miss_per_issue_active.ratio',
        # 'smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio',
        # 'smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio',
        # 'smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio',
        # 'smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio',
        # 'smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio',
        # 'smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio',
        # 'smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio',
        # 'smsp__average_warps_issue_stalled_wait_per_issue_active.ratio',
    ]


    print(f"\n✓ Metrics to collect: {metrics}")

    try:
        # IMPORTANT: Force PyTorch to create its CUDA context BEFORE initializing profiler
        # This ensures the profiler reuses PyTorch's context instead of creating a new one
        print("\nInitializing PyTorch CUDA context...")
        _ = torch.zeros(1, device='cuda')
        torch.cuda.synchronize()
        print("✓ PyTorch CUDA context created")

        # Create profiler
        print("\nCreating profiler session...")
        profiler = arp.ProfilerSession(
            metrics=metrics,
            device_id=0
        )
        print("✓ Profiler created")

        # Initialize
        print("\nInitializing profiler...")
        profiler.initialize()
        print("✓ Profiler initialized")

        M , N , K = 4096, 4096, 2048

        x = torch.randn(M, K, device='cuda',dtype=torch.bfloat16)
        y = torch.randn(N, K, device='cuda',dtype=torch.bfloat16)

        # Start profiling
        print("\nStarting profiling...")
        profiler.start()
        print("✓ Profiling started")

        # Run a simple kernel
        print("\nRunning CUDA kernel (matrix multiplication)...")
        
        for _ in range(10):
            z = torch.matmul(x, y.T)
            
        torch.cuda.synchronize()
        print("✓ Kernel executed")

        # Stop profiling
        print("\nStopping profiling...")
        profiler.stop()
        print("✓ Profiling stopped")

        # Get results
        print("\nRetrieving results...")
        results = profiler.get_results()
        print("✓ Results retrieved")

        # Save results manually
        import json
        import os
        os.makedirs('./results', exist_ok=True)
        with open('./results/profiling_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        print("✓ Results saved to ./results/profiling_results.json")

        # Print results
        print("\n" + "-" * 60)
        print("Profiling Results:")
        print("-" * 60)

        if 'metrics' in results:
            for metric_name, metric_data in results['metrics'].items():
                print(f"\n{metric_name}:")
                if 'values' in metric_data and 'ranges' in metric_data:
                    for range_name, value in zip(metric_data['ranges'], metric_data['values']):
                        print(f"  {range_name}: {value:,.2f}")
                else:
                    print(f"  {metric_data}")
        else:
            print("No metrics data found in results")
            print(f"Results: {results}")

        # Finalize
        print("\n" + "-" * 60)
        print("Finalizing profiler...")
        profiler.finalize()
        print("✓ Profiler finalized")

        print("\n" + "=" * 60)
        print("✓ All tests passed!")
        print("=" * 60)

    except Exception as e:
        print(f"\n✗ Error during profiling: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def test_multiple_kernels(arp):
    """Test profiling multiple kernel launches."""
    print("\n" + "=" * 60)
    print("Test 3: Multiple Kernel Launches")
    print("=" * 60)

    try:
        import torch
        if not torch.cuda.is_available():
            print("Skipping (CUDA not available)")
            return
    except ImportError:
        print("Skipping (PyTorch not available)")
        return

    try:
        # Force PyTorch CUDA context creation first
        _ = torch.zeros(1, device='cuda')
        torch.cuda.synchronize()

        profiler = arp.ProfilerSession(
            metrics=['smsp__cycles_elapsed.avg'],
            device_id=0
        )

        profiler.initialize()
        profiler.start()

        # Launch multiple kernels
        print("\nLaunching 3 different kernels...")

        # Kernel 1: Matrix multiplication
        x = torch.randn(512, 512, device='cuda')
        y = x @ x.T
        torch.cuda.synchronize()
        print("  ✓ Kernel 1: MatMul (512x512)")

        # Kernel 2: Element-wise operations
        z = torch.sin(x) + torch.cos(y)
        torch.cuda.synchronize()
        print("  ✓ Kernel 2: Element-wise (sin+cos)")

        # Kernel 3: Reduction
        w = z.sum()
        torch.cuda.synchronize()
        print("  ✓ Kernel 3: Reduction (sum)")

        profiler.stop()
        results = profiler.get_results()

        print("\n" + "-" * 60)
        print("Results:")
        print("-" * 60)

        if 'metrics' in results:
            for metric_name, metric_data in results['metrics'].items():
                print(f"\n{metric_name}:")
                if 'ranges' in metric_data:
                    print(f"  Number of kernels profiled: {len(metric_data['ranges'])}")
                    for i, (range_name, value) in enumerate(zip(metric_data['ranges'], metric_data['values']), 1):
                        print(f"  Kernel {i} ({range_name}): {value:,.2f}")

        profiler.finalize()

        print("\n✓ Multiple kernel test passed!")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Run all tests."""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "AutoRange Profiling Module Test" + " " * 16 + "║")
    print("╚" + "=" * 58 + "╝")
    print()

    # Test 1: Import
    arp = test_import()

    # Test 2: Basic profiling
    test_basic_profiling(arp)

    # # Test 3: Multiple kernels
    # test_multiple_kernels(arp)

    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
