#!/usr/bin/env python3
"""
Test script for activity_trace module.

This demonstrates how to use the ActivityTracer to measure kernel execution times,
similar to bench_kineto in PyTorch.
"""

import torch
import activity_trace

# ============= Test Functions =============

def test_basic():
    """Basic test with simple CUDA operations."""
    print("=" * 60)
    print("Test 1: Basic CUDA operations")
    print("=" * 60)

    # Create tracer
    tracer = activity_trace.ActivityTracer()

    # Prepare tensors BEFORE tracing (avoid capturing initialization kernels)
    a = torch.randn(2048, 2048, device='cuda',dtype=torch.bfloat16)
    b = torch.randn(2048, 2048, device='cuda',dtype=torch.bfloat16)
    torch.cuda.synchronize()

    # Start tracing
    tracer.start()

    for i in range(10):
        c = torch.mm(a, b)

    torch.cuda.synchronize()

    # Stop tracing
    tracer.stop()

    # Get all kernel records
    records = tracer.get_kernel_records()
    print(f"Captured {len(records)} kernel records:")
    for r in records[:10]:  # Print first 10
        print(f"  {r.name}: {r.duration_us():.2f} us")

    if len(records) > 10:
        print(f"  ... and {len(records) - 10} more")

    print()


def test_pattern_matching():
    """Test kernel name pattern matching."""
    print("=" * 60)
    print("Test 2: Pattern matching for specific kernels")
    print("=" * 60)

    tracer = activity_trace.ActivityTracer()

    # Prepare tensors BEFORE tracing
    a = torch.randn(2048, 2048, device='cuda',dtype=torch.bfloat16)
    b = torch.randn(2048, 2048, device='cuda',dtype=torch.bfloat16)
    torch.cuda.synchronize()

    # Start tracing
    tracer.start()

    # Run matrix multiplications
    for i in range(20):
        c = torch.mm(a, b)

    torch.cuda.synchronize()
    tracer.stop()

    # Try to find GEMM kernels
    records = tracer.get_kernel_records()

    # Print unique kernel names
    unique_names = set(r.name for r in records)
    print(f"Unique kernel names ({len(unique_names)}):")
    for name in sorted(unique_names):
        print(f"  {name}")

    # Try common patterns for GEMM
    patterns = ["gemm", "Gemm", "GEMM", "sgemm", "cutlass", "ampere","nvjet"]

    print("\nTrying to match GEMM-like kernels:")
    for pattern in patterns:
        matching = [r for r in records if pattern in r.name]
        if matching:
            try:
                avg_us = tracer.get_average_duration(pattern, count=10)
                print(f"  '{pattern}': {len(matching)} matches, avg={avg_us:.2f} us (last 10)")
            except RuntimeError as e:
                print(f"  '{pattern}': {len(matching)} matches, error: {e}")

    print()


def test_count_parameter():
    """Test the count parameter for averaging."""
    print("=" * 60)
    print("Test 3: Count parameter for selective averaging")
    print("=" * 60)

    tracer = activity_trace.ActivityTracer()

    # Prepare tensors BEFORE tracing
    a = torch.randn(2048, 2048, device='cuda')
    b = torch.randn(2048, 2048, device='cuda')

    # Warmup (before tracing)
    for i in range(5):
        c = torch.mm(a, b)
    torch.cuda.synchronize()

    # Start tracing
    tracer.start()

    # Actual runs
    for i in range(30):
        c = torch.mm(a, b)

    torch.cuda.synchronize()
    tracer.stop()

    records = tracer.get_kernel_records()

    # Find any pattern that exists
    if records:
        # Use the first kernel's name as pattern
        pattern = records[0].name[:20]  # First 20 chars

        try:
            avg_all = tracer.get_average_duration(pattern, count=-1)
            avg_10 = tracer.get_average_duration(pattern, count=10)
            avg_5 = tracer.get_average_duration(pattern, count=5)

            print(f"Pattern: '{pattern}'")
            print(f"  Average (all):    {avg_all:.2f} us")
            print(f"  Average (last 10): {avg_10:.2f} us")
            print(f"  Average (last 5):  {avg_5:.2f} us")
        except RuntimeError as e:
            print(f"Error: {e}")

    print()

if __name__ == "__main__":
    print("CUPTI Activity Trace Module Test")
    print(f"Version: {activity_trace.__version__}")
    print()

    # Check CUDA availability
    if not torch.cuda.is_available():
        print("CUDA is not available!")
        exit(1)

    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print()

    test_basic()
    test_pattern_matching()
    test_count_parameter()

    print("All tests completed!")
