"""
Advanced usage example for InferenceKit.
Demonstrates multi-provider setup with routing and monitoring.
"""

import asyncio
from inferencekit import Router, ModelConfig, ProviderConfig
from inferencekit.types import ProviderType, ModelType, Router as RouterClass
from inferencekit.monitoring import MetricsCollector, Logger, Tracer

async def main():
    """Advanced usage example with multiple providers and monitoring."""

    # Configure multiple models
    configs = [
        ModelConfig(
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
        ),
        ModelConfig(
            provider=ProviderType.ANTHROPIC,
            model_name="claude-3-haiku-20240307",
            provider_config=ProviderConfig(
                api_key="your-anthropic-api-key",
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
        ),
        ModelConfig(
            provider=ProviderType.LOCAL,
            model_name="llama2",
            provider_config=ProviderConfig(
                api_key="ollama",  # Indicates Ollama engine
                timeout=60.0,
                max_retries=3
            ),
            cache={
                "enabled": True,
                "max_size": 500,
                "similarity_threshold": 0.8,
                "ttl_seconds": 1800
            },
            temperature=0.7,
            max_tokens=1000
        )
    ]

    # Configure monitoring
    monitoring_config = {
        "metrics": {
            "enabled": True,
            "sample_rate": 1.0,
            "max_metrics_age": "1 hour",
            "max_metrics_count": 1000
        },
        "logger": {
            "enabled": True,
            "level": "INFO",
            "format": "json",
            "log_file": "./logs/inferencekit.log",
            "max_log_size": 10 * 1024 * 1024,  # 10MB
            "backup_count": 5
        },
        "tracer": {
            "enabled": True,
            "sampling_rate": 0.1,
            "max_trace_age": "1 hour"
        }
    }

    # Initialize router with routing strategy
    router = Router(
        configs,
        routing_strategy=RouterClass.RoutingStrategy.LOWEST_COST,
        cache_config={"enabled": True, "max_size": 2000},
        monitoring_config=monitoring_config,
        streaming_config={"max_concurrent_streams": 10, "default_timeout": 60.0}
    )

    await router.initialize()

    try:
        # Example 1: Basic generation with routing
        print("=== Basic Generation with Routing ===")
        prompt = "Explain the theory of relativity in simple terms."
        print(f"Routing prompt: {prompt}")

        response = await router.generate(prompt)
        print(f"Response from {response.metadata.get('model')}: {response.content[:100]}...")

        # Example 2: Chat with specific model
        print("\n=== Chat with Specific Model ===")
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Write a short story about a robot."}
        ]

        chat_response = await router.chat(
            messages,
            model="llama2",  # Force use of local model
            provider=ProviderType.LOCAL
        )
        print(f"Chat response: {chat_response.content[:200]}...")

        # Example 3: Batch generation
        print("\n=== Batch Generation ===")
        prompts = [
            "Write a haiku about spring.",
            "Summarize the plot of Romeo and Juliet.",
            "Translate 'Hello, how are you?' to Spanish.",
            "Explain blockchain technology.",
            "Write a poem about friendship."
        ]

        batch_response = await router.batch_generate(
            prompts,
            batch_size=3,
            max_concurrency=5,
            temperature=0.6
        )

        print(f"Batch results: {len(batch_response.results)} successful")
        print(f"Failed requests: {len(batch_response.failed_requests)}")

        # Example 4: Streaming
        print("\n=== Streaming Example ===")
        # Note: Streaming requires provider support
        try:
            # This would need to be implemented with actual streaming support
            print("Streaming not implemented in this example")
        except Exception as e:
            print(f"Streaming error: {e}")

        # Example 5: Get router statistics
        print("\n=== Router Statistics ===")
        stats = await router.get_stats()
        print(f"Total requests: {stats['total_requests']}")
        print(f"Successful requests: {stats['successful_requests']}")
        print(f"Failed requests: {stats['failed_requests']}")
        print(f"Average latency: {stats['average_latency']:.2f}s")
        print(f"Total cost: ${stats['total_cost']:.4f}")

        # Example 6: Get health status
        print("\n=== Health Status ===")
        health = await router.get_health()
        for model_name, status in health.items():
            print(f"{model_name}: {'Healthy' if status['healthy'] else 'Unhealthy'}")

        # Example 7: Dynamic model management
        print("\n=== Dynamic Model Management ===")
        # Add a new model dynamically
        new_model_config = ModelConfig(
            provider=ProviderType.OPENAI,
            model_name="gpt-4",
            provider_config=ProviderConfig(
                api_key="your-openai-api-key",
                timeout=30.0,
                max_retries=3
            )
        )

        await router.add_model(new_model_config)
        print(f"Added new model: gpt-4")

        # Use the new model
        response = await router.generate(
            "Write a complex analysis of quantum mechanics.",
            model="gpt-4"
        )
        print(f"Response from gpt-4: {response.content[:100]}...")

        # Remove a model
        await router.remove_model("llama2")
        print(f"Removed model: llama2")

        # Example 8: Cache statistics
        print("\n=== Cache Statistics ===")
        cache_stats = await router.get_cache_stats()
        for model_name, stats in cache_stats.items():
            print(f"{model_name}: {stats['size']} entries")

        # Example 9: Search history
        print("\n=== Search History ===")
        search_results = await router.search_history("quantum")
        print(f"Found {len(search_results)} requests matching 'quantum'")

    finally:
        # Always shutdown
        await router.shutdown()

    # Example 10: Using context managers for tracing
    print("\n=== Context Manager Tracing ===")
    tracer = Tracer(enabled=True)

    with tracer.start_trace("example_operation") as trace:
        trace.log_event("starting_operation")
        # Your code here
        trace.log_event("operation_completed")

    # Example 11: Error handling
    print("\n=== Error Handling ===")
    try:
        # This would cause an error (invalid API key)
        bad_config = ModelConfig(
            provider=ProviderType.OPENAI,
            model_name="text-davinci-003",
            provider_config=ProviderConfig(
                api_key="invalid-key",
                timeout=30.0,
                max_retries=3
            )
        )
        bad_router = Router([bad_config])
        await bad_router.initialize()

        response = await bad_router.generate("This will fail")
    except Exception as e:
        print(f"Error handled: {e}")

if __name__ == "__main__":
    asyncio.run(main())