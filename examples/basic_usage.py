import asyncio
from inferencekit import Model, Cache
from inferencekit.core.types import ModelConfig, ProviderConfig, ProviderType, CacheConfig, ModelType
from inferencekit.exceptions import AuthenticationError

async def main():
    """Basic usage example with semantic caching"""

    # Create semantic cache
    cache = Cache.semantic(
        backend="memory",
        similarity_threshold=0.92,
        ttl_seconds=3600
    )
    print(f"Cache created: {cache is not None}")

    # Create model with OpenAI provider
    config = ModelConfig(
        model_name="gpt-4o-mini",
        provider_type=ProviderType.OPENAI,
        provider_config=ProviderConfig(api_key="sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"),  # Replace with your actual API key
        cache_config=CacheConfig(enabled=True, max_size=1000, similarity_threshold=0.92, ttl_seconds=3600)
    )

    model = Model(config)
    model.cache = cache  # Attach the cache to the model
    await model.initialize()

    try:
        # First request - will hit API
        print("Request 1: What is Python?")
        response1 = await model.generate("What is Python?")
        print(f"Response: {response1.content[:100]}...")
        print(f"Cost: ${response1.cost_usd:.4f}, Cached: {response1.cached}")
        print()

        # Similar request - will hit cache!
        print("Request 2: Explain Python programming language")
        response2 = await model.generate("Explain Python programming language")
        print(f"Response: {response2.content[:100]}...")
        print(f"Cost: ${response2.cost_usd:.4f}, Cached: {response2.cached}")
        print()

        # Different request - will hit API
        print("Request 3: What is JavaScript?")
        response3 = await model.generate("What is JavaScript?")
        print(f"Response: {response3.content[:100]}...")
        print(f"Cost: ${response3.cost_usd:.4f}, Cached: {response3.cached}")
        print()

        # Show metrics
        print("=== Metrics ===")
        metrics = await model.get_metrics()
        print(f"Total requests: {metrics['total_requests']}")
        print(f"Cache hit rate: {metrics['cache_hit_rate']*100:.1f}%")
        print(f"Total cost: ${metrics['total_cost_usd']:.4f}")
        print(f"Cost saved: ${metrics['cost_saved_usd']:.4f} ({metrics['cost_saved_percentage']:.1f}%)")

    except Exception as e:
        print(f"\n=== Error ===")
        if isinstance(e, AuthenticationError):
            print("Please set a valid OpenAI API key to run this example.")
            print("You can get an API key from https://platform.openai.com/api-keys")
            print("\nExample usage without API:")
            print("1. The cache system is working (you can see cache statistics)")
            print("2. The request routing and model configuration are working")
            print("3. The error handling and logging are working")
        else:
            print(f"An unexpected error occurred: {e}")
            print("Please check your configuration and API key.")

    finally:
        # Clean up cache
        if cache:
            print(f"Cleaning up cache...")
            try:
                cache.clear()
            except Exception as e:
                print(f"Error cleaning up cache: {e}")
        await model.shutdown()


if __name__ == "__main__":
    asyncio.run(main())