"""
Examples demonstrating streaming functionality in InferenceKit.
"""

import asyncio
import time
from typing import List, Dict, Any

from inferencekit.core.streaming import (
    streaming_manager,
    StreamFormat,
    StreamChunk,
    StreamMetrics,
    StreamState,
    streaming_context,
    stream_text_with_progress,
)
from inferencekit.core.types import (
    ProviderType,
    ModelType,
    Request,
    Response,
)
from inferencekit.exceptions import StreamingError


async def example_basic_streaming():
    """Basic streaming example."""
    print("=== Basic Streaming Example ===")

    # Create a streaming request
    async for chunk in streaming_manager.stream_generate(
        prompt="Hello, this is a test of streaming functionality.",
        model="gpt-3.5-turbo",
        provider=ProviderType.OPENAI,
        max_tokens=100
    ):
        if isinstance(chunk, str):
            print(f"Chunk: {chunk}")
        elif isinstance(chunk, StreamChunk):
            print(f"Chunk (format={chunk.format}): {chunk.data}")

    print("\n")


async def example_chat_streaming():
    """Streaming chat example."""
    print("=== Chat Streaming Example ===")

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Tell me a story about a dragon."},
        {"role": "assistant", "content": "Once upon a time, in a faraway land, there lived a majestic dragon named..."},
        {"role": "user", "content": "What happened next?"}
    ]

    async for chunk in streaming_manager.stream_chat(
        messages=messages,
        model="gpt-3.5-turbo",
        provider=ProviderType.OPENAI,
        max_tokens=200
    ):
        if isinstance(chunk, str):
            print(f"Chunk: {chunk}")
        elif isinstance(chunk, StreamChunk):
            print(f"Chunk (format={chunk.format}): {chunk.data}")

    print("\n")


async def example_progress_streaming():
    """Streaming with progress updates."""
    print("=== Progress Streaming Example ===")

    async def progress_callback(progress: float):
        print(f"Progress: {progress * 100:.1f}%")

    async for chunk in stream_text_with_progress(
        prompt="This is a test of streaming with progress updates.",
        model="gpt-3.5-turbo",
        provider=ProviderType.OPENAI,
        progress_callback=progress_callback,
        max_tokens=150
    ):
        if isinstance(chunk, str):
            print(f"Chunk: {chunk}")

    print("\n")


async def example_context_manager():
    """Streaming with context manager."""
    print("=== Context Manager Streaming Example ===")

    async with streaming_context(
        prompt="This is a test of the streaming context manager.",
        model="gpt-3.5-turbo",
        provider=ProviderType.OPENAI,
        max_tokens=100
    ) as stream:
        async for chunk in stream:
            if isinstance(chunk, str):
                print(f"Chunk: {chunk}")

    print("\n")


async def example_metrics_monitoring():
    """Streaming with metrics monitoring."""
    print("=== Metrics Monitoring Example ===")

    request = {
        "model": "gpt-3.5-turbo",
        "provider": ProviderType.OPENAI,
        "type": ModelType.TEXT,
        "prompt": "This is a test of streaming metrics.",
        "parameters": {"max_tokens": 100}
    }

    # Start streaming
    stream = streaming_manager.stream_generate(
        prompt=request["prompt"],
        model=request["model"],
        provider=request["provider"],
        **request["parameters"]
    )

    # Collect chunks and monitor metrics
    results = []
    start_time = time.time()

    try:
        async for chunk in stream:
            results.append(chunk)
            # Print metrics periodically
            if len(results) % 5 == 0:
                metrics = streaming_manager.get_stream_metrics(request["prompt"])
                if metrics:
                    print(f"Chunks: {metrics['total_chunks']}, Bytes: {metrics['total_bytes']}")

    finally:
        # Get final metrics
        metrics = streaming_manager.get_stream_metrics(request["prompt"])
        if metrics:
            duration = time.time() - start_time
            print(f"\nFinal Metrics:")
            print(f"  Total chunks: {metrics['total_chunks']}")
            print(f"  Total bytes: {metrics['total_bytes']}")
            print(f"  Duration: {duration:.2f}s")
            print(f"  Average bandwidth: {metrics['total_bytes'] / duration:.2f} bytes/sec")

    print("\n")


async def example_multiple_streams():
    """Example with multiple concurrent streams."""
    print("=== Multiple Streams Example ===")

    async def run_stream(prompt: str, stream_id: int):
        print(f"Starting stream {stream_id}")
        try:
            async for chunk in streaming_manager.stream_generate(
                prompt=prompt,
                model="gpt-3.5-turbo",
                provider=ProviderType.OPENAI,
                max_tokens=50
            ):
                print(f"Stream {stream_id}: {chunk}")
        except StreamingError as e:
            print(f"Stream {stream_id} failed: {e}")
        finally:
            print(f"Stream {stream_id} completed")

    # Create multiple streams
    prompts = [
        "First stream prompt",
        "Second stream prompt",
        "Third stream prompt with more content",
        "Fourth stream prompt"
    ]

    tasks = []
    for i, prompt in enumerate(prompts):
        tasks.append(run_stream(prompt, i + 1))

    # Run all streams concurrently
    await asyncio.gather(*tasks)

    print("\n")


async def example_error_handling():
    """Example with error handling."""
    print("=== Error Handling Example ===")

    try:
        # This would fail if the provider is not configured
        async for chunk in streaming_manager.stream_generate(
            prompt="This should fail",
            model="invalid-model",
            provider=ProviderType.OPENAI,
            max_tokens=50
        ):
            pass
    except StreamingError as e:
        print(f"Caught streaming error: {e}")

    print("\n")


async def example_sync_streaming():
    """Example of synchronous streaming."""
    print("=== Synchronous Streaming Example ===")

    # Create sync streaming wrapper
    sync_stream = streaming_manager.stream_generate_sync(
        prompt="This is a test of synchronous streaming.",
        model="gpt-3.5-turbo",
        provider=ProviderType.OPENAI,
        max_tokens=100
    )

    # Use sync iteration
    for chunk in sync_stream:
        print(f"Sync chunk: {chunk}")

    print("\n")


async def main():
    """Run all streaming examples."""

    # Run examples
    await example_basic_streaming()
    await example_chat_streaming()
    await example_progress_streaming()
    await example_context_manager()
    await example_metrics_monitoring()
    await example_multiple_streams()
    await example_error_handling()
    await example_sync_streaming()


if __name__ == "__main__":
    asyncio.run(main())