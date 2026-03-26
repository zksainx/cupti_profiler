#!/usr/bin/env python3
"""
Test script for pc_sampling module.

This script tests the PC sampling functionality by profiling
simple PyTorch CUDA kernels and analyzing stall patterns.
"""

import sys

def test_import():
    """Test module import."""
    print("=" * 60)
    print("PC Sampling Module Test")
    print("=" * 60)
    try:
        import pc_sampling as pcs
        print(f"✓ Module imported successfully")
        print(f"✓ Version: {pcs.__version__}")
        return pcs
    except ImportError as e:
        print(f"✗ Failed to import module: {e}")
        sys.exit(1)


def test_matmul_kernel(pcs):
    """Test PC sampling with matrix multiplication kernel."""
    print("\n" + "=" * 60)
    print("Test: MatMul Kernel (2048x2048)")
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
        # Create PyTorch CUDA context
        _ = torch.zeros(1, device='cuda')
        torch.cuda.synchronize()

        sampler = pcs.PCSamplingSession(device_id=0, sampling_period=7)
        sampler.initialize()
        

        # Large MatMul kernel
        print("\nRunning MatMul kernel (2048x2048)...")
        x = torch.randn(2048, 2048, device='cuda')
        
        sampler.start()
        y = x @ x.T
        torch.cuda.synchronize()
        print("  ✓ Kernel executed")

        sampler.stop()

        stats = sampler.get_statistics()
        stalls = sampler.get_stall_distribution()

        print("\n" + "-" * 60)
        print("Results:")
        print("-" * 60)
        print(f"  Total samples: {stats['total_samples']:,}")
        print(f"  Dropped samples: {stats['dropped_samples']:,}")
        print(f"  Unique PC locations: {stats['collected_pc_samples']:,}")

        if stalls:
            sorted_stalls = sorted(stalls.items(), key=lambda x: x[1], reverse=True)[:10]
            print("\n  Top 10 stall reasons:")
            for reason, count in sorted_stalls:
                pct = (count / stats['total_samples']) * 100 if stats['total_samples'] > 0 else 0
                print(f"    {reason}: {count:,} ({pct:.1f}%)")

        # Get hotspots
        print("\n" + "-" * 60)
        print("Top 5 Instruction Hotspots:")
        print("-" * 60)
        hotspots = sampler.get_hotspots(top_n=5)

        if hotspots:
            for i, hotspot in enumerate(hotspots, 1):
                print(f"\n  Hotspot #{i}:")
                print(f"    PC Offset: 0x{hotspot['pc_offset']:x}")
                print(f"    Function Name: {hotspot['function_name']}")
                print(f"    Correlation ID: {hotspot['correlation_id']}")
                print(f"    Total Samples: {hotspot['total_samples']:,}")
                if hotspot['stall_reasons']:
                    print(f"    Stall Reasons:")
                    for reason, count in sorted(hotspot['stall_reasons'].items(),
                                                 key=lambda x: x[1], reverse=True)[:5]:
                        print(f"      {reason}: {count:,}")
        else:
            print("  No hotspots collected")

        sampler.finalize()

        if stats['total_samples'] > 0:
            print("\n✓ MatMul kernel test passed!")
        else:
            print("\n✗ No data collected")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()


def test_convolution_kernel(pcs):
    """Test PC sampling with convolution operation."""
    print("\n" + "=" * 60)
    print("Test: Convolution Kernel (128x128)")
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
        # Create PyTorch CUDA context
        _ = torch.zeros(1, device='cuda')
        torch.cuda.synchronize()

        sampler = pcs.PCSamplingSession(device_id=0)
        sampler.initialize()
        
        # Convolution operation
        print("\nRunning convolution kernel (128x128)...")
        conv = torch.nn.Conv2d(4, 64, 3, padding=1).cuda()
        img = torch.randn(8, 4, 128, 128, device='cuda')

        sampler.start()
        out = conv(img)
        torch.cuda.synchronize()
        print("  ✓ Kernel executed")

        sampler.stop()

        stats = sampler.get_statistics()
        stalls = sampler.get_stall_distribution()

        print("\n" + "-" * 60)
        print("Results:")
        print("-" * 60)
        print(f"  Total samples: {stats['total_samples']:,}")
        print(f"  Dropped samples: {stats['dropped_samples']:,}")
        print(f"  Unique PC locations: {stats['collected_pc_samples']:,}")

        if stalls:
            sorted_stalls = sorted(stalls.items(), key=lambda x: x[1], reverse=True)[:5]
            print("\n  Top 5 stall reasons:")
            for reason, count in sorted_stalls:
                pct = (count / stats['total_samples']) * 100 if stats['total_samples'] > 0 else 0
                print(f"    {reason}: {count:,} ({pct:.1f}%)")

        # Get hotspots
        print("\n" + "-" * 60)
        print("Top 5 Instruction Hotspots:")
        print("-" * 60)
        hotspots = sampler.get_hotspots(top_n=5)

        if hotspots:
            for i, hotspot in enumerate(hotspots, 1):
                print(f"\n  Hotspot #{i}:")
                print(f"    PC Offset: 0x{hotspot['pc_offset']:x}")
                print(f"    Function Name: {hotspot['function_name']}")
                print(f"    Correlation ID: {hotspot['correlation_id']}")
                print(f"    Total Samples: {hotspot['total_samples']:,}")
                if hotspot['stall_reasons']:
                    print(f"    Stall Reasons:")
                    for reason, count in sorted(hotspot['stall_reasons'].items(),
                                                 key=lambda x: x[1], reverse=True)[:3]:
                        print(f"      {reason}: {count:,}")
        else:
            print("  No hotspots collected")

        sampler.finalize()

        if stats['total_samples'] > 0:
            print("\n✓ Convolution kernel test passed!")
        else:
            print("\n✗ No data collected")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Run all tests."""
    pcs = test_import()
    test_matmul_kernel(pcs)
    # test_convolution_kernel(pcs)

    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
