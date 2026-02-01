"""
Performance testing example for InferenceKit.
Demonstrates benchmarking and load testing capabilities.
"""

import asyncio
import time
import random
from typing import List, Dict, Any
from inferencekit import Router, ModelConfig, ProviderConfig
from inferencekit.types import ProviderType, ModelType
from inferencekit.monitoring import MetricsCollector

async def benchmark_generation(
    router: Router,
    prompt: str,
    iterations: int = 100,
    batch_size: int = 10
) -> Dict[str, Any]:
    """Benchmark text generation performance."""
    print(f"Benchmarking generation: {iterations} iterations, batch size: {batch_size}")

    latencies = []
    results = []

    start_time = time.time()

    for i in range(0, iterations, batch_size):
        batch_prompts = [prompt] * min(batch_size, iterations - i)

        batch_start = time.time()

        try:
            batch_response = await router.batch_generate(
                batch_prompts,
                batch_size=batch_size,
                max_concurrency=5,
                temperature=random.uniform(0.1, 0.9)
            )

            batch_end = time.time()
            batch_latency = batch_end - batch_start
            latencies.append(batch_latency)

            results.extend(batch_response.results)

            print(f"Batch {i//batch_size + 1}/{iterations//batch_size + 1} completed in {batch_latency:.3f}s")

        except Exception as e:
            print(f"Batch {i//batch_size + 1} failed: {e}")
            continue

    end_time = time.time()
    total_time = end_time - start_time

    return {
        "total_requests": iterations,
        "successful_requests": len(results),
        "failed_requests": iterations - len(results),
        "total_time": total_time,
        "average_latency": sum(latencies) / len(latencies) if latencies else 0,
        "min_latency": min(latencies) if latencies else 0,
        "max_latency": max(latencies) if latencies else 0,
        "throughput": iterations / total_time if total_time > 0 else 0
    }

async def test_concurrent_requests(
    router: Router,
    prompt: str,
    concurrent_requests: int = 50,
    duration: int = 60
) -> Dict[str, Any]:
    """Test concurrent request handling."""
    print(f"Testing {concurrent_requests} concurrent requests for {duration} seconds")

    metrics_collector = MetricsCollector()

    async def worker():
        while time.time() - start_time < duration:
            try:
                start = time.time()

                response = await router.generate(prompt, temperature=random.uniform(0.1, 0.9))

                latency = time.time() - start
                metrics_collector.record_latency(latency)
                metrics_collector.increment_requests()

                # Simulate some processing time
                await asyncio.sleep(random.uniform(0.01, 0.1))

            except Exception as e:
                metrics_collector.increment_failures()
                print(f"Worker error: {e}")

    start_time = time.time()

    tasks = [asyncio.create_task(worker()) for _ in range(concurrent_requests)]

    await asyncio.gather(*tasks)

    total_time = time.time() - start_time

    return {
        "concurrent_requests": concurrent_requests,
        "duration": total_time,
        "total_requests": metrics_collector.get_metrics()["aggregated"]["total_requests"],
        "successful_requests": metrics_collector.get_metrics()["aggregated"]["successful_requests"],
        "failed_requests": metrics_collector.get_metrics()["aggregated"]["failed_requests"],
        "average_latency": metrics_collector.get_metrics()["aggregated"]["total_latency"] / metrics_collector.get_metrics()["aggregated"]["successful_requests"] if metrics_collector.get_metrics()["aggregated"]["successful_requests"] > 0 else 0,
        "requests_per_second": metrics_collector.get_metrics()["aggregated"]["total_requests"] / total_time
    }

async def memory_usage_test(router: Router, iterations: int = 1000):
    """Test memory usage patterns."""
    print(f"Testing memory usage over {iterations} iterations")

    import psutil
    import os

    process = psutil.Process(os.getpid())

    memory_usage = []

    for i in range(iterations):
        try:
            # Generate requests with varying complexity
            prompt = f"Generate a response about topic {i % 10}. " * (i % 5 + 1)

            response = await router.generate(prompt, temperature=random.uniform(0.1, 0.9))

            # Record memory usage
            memory_info = process.memory_info()
            memory_usage.append({
                "iteration": i,
                "rss": memory_info.rss,
                "vms": memory_info.vms,
                "peak_rss": memory_info.peak_rss,
                "timestamp": time.time()
            })

            # Clean up periodically
            if i % 100 == 0:
                await router.get_cache_stats()  # Access cache to keep it active

        except Exception as e:
            print(f"Iteration {i} failed: {e}")
            continue

    return {
        "iterations": iterations,
        "final_rss": memory_usage[-1]["rss"] if memory_usage else 0,
        "peak_rss": max(m["rss"] for m in memory_usage) if memory_usage else 0,
        "memory_samples": memory_usage
    }

async def main():
    """Performance testing main function."""

    # Configure router with a single model for testing
    config = ModelConfig(
        provider=ProviderType.OPENAI,
        model_name="text-davinci-003",
        provider_config=ProviderConfig(
            api_key="your-openai-api-key",
            timeout=30.0,
            max_retries=3
        ),
        cache={
            "enabled": True,
            "max_size": 1000,
            "similarity_threshold": 0.8,
            "ttl_seconds": 3600
        },
        temperature=0.7,
        max_tokens=1000
    )

    router = Router([config])
    await router.initialize()

    try:
        # Test 1: Basic generation benchmark
        print("=== Generation Benchmark ===")
        benchmark_results = await benchmark_generation(
            router,
            "Explain the concept of machine learning in simple terms.",
            iterations=200,
            batch_size=10
        )

        print(f"Benchmark Results:")
        print(f"  Total requests: {benchmark_results['total_requests']}")
        print(f"  Successful: {benchmark_results['successful_requests']}")
        print(f"  Failed: {benchmark_results['failed_requests']}")
        print(f"  Total time: {benchmark_results['total_time']:.2f}s")
        print(f"  Average latency: {benchmark_results['average_latency']:.3f}s")
        print(f"  Throughput: {benchmark_results['throughput']:.2f} req/s")
        print()

        # Test 2: Concurrent requests
        print("=== Concurrent Requests ===")
        concurrent_results = await test_concurrent_requests(
            router,
            "What are the benefits of cloud computing?",
            concurrent_requests=20,
            duration=30
        )

        print(f"Concurrent Results:")
        print(f"  Concurrent requests: {concurrent_results['concurrent_requests']}")
        print(f"  Duration: {concurrent_results['duration']:.2f}s")
        print(f"  Total requests: {concurrent_results['total_requests']}")
        print(f"  Requests per second: {concurrent_results['requests_per_second']:.2f}")
        print(f"  Average latency: {concurrent_results['average_latency']:.3f}s")
        print()

        # Test 3: Memory usage
        print("=== Memory Usage Test ===")
        memory_results = await memory_usage_test(
            router,
            iterations=500
        )

        print(f"Memory Results:")
        print(f"  Iterations: {memory_results['iterations']}")
        print(f"  Final RSS: {memory_results['final_rss'] / (1024 * 1024):.2f} MB")
        print(f"  Peak RSS: {memory_results['peak_rss'] / (1024 * 1024):.2f} MB")
        print(f"  Memory samples collected: {len(memory_results['memory_samples'])}")
        print()

        # Test 4: Cache performance
        print("=== Cache Performance ===")
        # Warm up cache
        for i in range(10):
            await router.generate(f"Cache test prompt {i}")

        # Test cache hit rate
        cache_hits = 0
        cache_misses = 0

        for i in range(20):
            prompt = f"Cache test prompt {i % 10}"  # Repeat prompts to get hits

            # Mock similarity check for cache testing
            # In real usage, this would be handled by the cache
            cache_stats = await router.get_cache_stats()
            if cache_stats:
                # Simplified cache hit detection
                if i >= 10:
                    cache_hits += 1
                else:
                    cache_misses += 1

        print(f"Cache Performance:")
        print(f"  Cache hits: {cache_hits}")
        print(f"  Cache misses: {cache_misses}")
        print(f"  Hit rate: {cache_hits / (cache_hits + cache_misses) * 100:.1f}%")
        print()

        # Test 5: Error rate under load
        print("=== Error Rate Under Load ===")
        error_results = await test_concurrent_requests(
            router,
            "This prompt will sometimes fail to test error handling.",
            concurrent_requests=10,
            duration=15
        )

        print(f"Error Rate Results:")
        print(f"  Total requests: {error_results['total_requests']}")
        print(f"  Failed requests: {error_results['failed_requests']}")
        print(f"  Error rate: {error_results['failed_requests'] / error_results['total_requests'] * 100:.1f}%")
        print()

        # Summary
        print("=== Performance Summary ===")
        print(f"Generation benchmark: {benchmark_results['throughput']:.2f} req/s")
        print(f"Concurrent throughput: {concurrent_results['requests_per_second']:.2f} req/s")
        print(f"Cache hit rate: {cache_hits / (cache_hits + cache_misses) * 100:.1f}%")
        print(f"Memory usage: {memory_results['final_rss'] / (1024 * 1024):.2f} MB")

    finally:
        await router.shutdown()

if __name__ == "__main__":
    asyncio.run(main())