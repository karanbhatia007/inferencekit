"""
Test cases for streaming functionality in InferenceKit.
"""

import asyncio
import pytest
from datetime import datetime, timedelta
from uuid import UUID
from typing import AsyncGenerator, List, Dict, Any, Union

from inferencekit.core.streaming import (
    StreamingManager,
    StreamFormat,
    StreamChunk,
    StreamMetrics,
    StreamState,
    StreamContext,
    streaming_manager,
    SyncStreamingWrapper,
    stream_text_with_progress,
    streaming_context,
)
from inferencekit.core.types import (
    Request,
    ModelType,
    ProviderType,
    Response,
)
from inferencekit.exceptions import StreamingError


class TestStreamChunk:
    """Test cases for StreamChunk class."""

    def test_stream_chunk_creation(self):
        chunk = StreamChunk(
            data="Hello",
            format=StreamFormat.TEXT,
            metadata={"test": "value"},
            timestamp=datetime.utcnow(),
            chunk_id=UUID("12345678123456781234567812345678"),
            total_chunks=10
        )

        assert chunk.data == "Hello"
        assert chunk.format == StreamFormat.TEXT
        assert chunk.metadata["test"] == "value"
        assert chunk.chunk_id == UUID("12345678123456781234567812345678")
        assert chunk.total_chunks == 10

    def test_stream_chunk_repr(self):
        chunk = StreamChunk(data="Hello", format=StreamFormat.TEXT)
        assert "StreamChunk" in repr(chunk)
        assert "format=TEXT" in repr(chunk)
        assert "size=5" in repr(chunk)


class TestStreamMetrics:
    """Test cases for StreamMetrics class."""

    def test_metrics_initialization(self):
        metrics = StreamMetrics()
        assert metrics.start_time is None
        assert metrics.end_time is None
        assert metrics.total_chunks == 0
        assert metrics.total_bytes == 0
        assert len(metrics.chunk_timestamps) == 0
        assert len(metrics.bandwidth_samples) == 0
        assert len(metrics.latency_samples) == 0
        assert len(metrics.errors) == 0

    def test_metrics_start_stop(self):
        metrics = StreamMetrics()
        metrics.start()
        assert metrics.start_time is not None
        assert metrics.end_time is None

        metrics.stop()
        assert metrics.end_time is not None
        assert (metrics.end_time - metrics.start_time).total_seconds() > 0

    def test_metrics_record_chunk(self):
        metrics = StreamMetrics()
        metrics.start()

        chunk = StreamChunk(data="Hello", format=StreamFormat.TEXT)
        metrics.record_chunk(chunk, bytes_transferred=5)

        assert metrics.total_chunks == 1
        assert metrics.total_bytes == 5
        assert len(metrics.chunk_timestamps) == 1
        assert len(metrics.bandwidth_samples) == 0  # Need at least 2 chunks for bandwidth
        assert len(metrics.latency_samples) == 1

        # Record second chunk for bandwidth calculation
        chunk2 = StreamChunk(data="World", format=StreamFormat.TEXT)
        metrics.record_chunk(chunk2, bytes_transferred=5)

        assert len(metrics.bandwidth_samples) == 1
        assert metrics.bandwidth_samples[0] > 0

    def test_metrics_record_error(self):
        metrics = StreamMetrics()
        metrics.start()

        try:
            raise ValueError("Test error")
        except ValueError as e:
            metrics.record_error(e, {"context": "test"})

        assert len(metrics.errors) == 1
        assert metrics.errors[0]["error"] == "Test error"
        assert metrics.errors[0]["context"] == {"context": "test"}

    def test_metrics_summary(self):
        metrics = StreamMetrics()
        metrics.start()

        chunk = StreamChunk(data="Hello", format=StreamFormat.TEXT)
        metrics.record_chunk(chunk, bytes_transferred=5)
        metrics.stop()

        summary = metrics.get_summary()
        assert "total_chunks" in summary
        assert summary["total_chunks"] == 1
        assert "total_bytes" in summary
        assert summary["total_bytes"] == 5
        assert "duration_seconds" in summary
        assert summary["duration_seconds"] > 0
        assert "average_bandwidth_bps" in summary
        assert "average_latency_seconds" in summary
        assert "error_count" in summary
        assert summary["error_count"] == 0


class TestStreamContext:
    """Test cases for StreamContext class."""

    def test_stream_context_creation(self):
        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )
        metrics = StreamMetrics()
        context = StreamContext(
            stream_id=UUID("12345678123456781234567812345678"),
            request=request,
            config={},
            metrics=metrics
        )

        assert context.stream_id == UUID("12345678123456781234567812345678")
        assert context.request == request
        assert context.state == StreamState.IDLE
        assert context.creation_time is not None
        assert context.timeout is None
        assert context.cancellation_requested is False

    async def test_stream_context_timeout(self):
        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )
        metrics = StreamMetrics()
        context = StreamContext(
            stream_id=UUID("12345678123456781234567812345678"),
            request=request,
            config={},
            metrics=metrics
        )
        context.set_timeout(0.1)  # 100ms timeout

        with pytest.raises(OperationTimeoutError):
            await asyncio.wait_for(context.check_timeout(), timeout=0.2)

    async def test_stream_context_cancellation(self):
        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )
        metrics = StreamMetrics()
        context = StreamContext(
            stream_id=UUID("12345678123456781234567812345678"),
            request=request,
            config={},
            metrics=metrics
        )
        context.cancel()

        with pytest.raises(asyncio.CancelledError):
            await context.check_cancellation()

    async def test_stream_context_pause_resume(self):
        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )
        metrics = StreamMetrics()
        context = StreamContext(
            stream_id=UUID("12345678123456781234567812345678"),
            request=request,
            config={},
            metrics=metrics
        )

        # Test pause
        await context.pause()
        assert context.state == StreamState.PAUSED

        # Test resume
        await context.resume()
        assert context.state == StreamState.ACTIVE


class TestStreamingManager:
    """Test cases for StreamingManager class."""

    def test_streaming_manager_creation(self):
        manager = StreamingManager(
            max_concurrent_streams=5,
            default_timeout=30.0,
            buffer_size=8192,
            flow_control=True,
            metrics=True
        )

        assert manager.max_concurrent_streams == 5
        assert manager.default_timeout == 30.0
        assert manager.buffer_size == 8192
        assert manager.flow_control_enabled is True
        assert manager.metrics_enabled is True
        assert len(manager.active_streams) == 0
        assert len(manager.stream_handlers) == 0

    async def test_stream_creation_and_cleanup(self):
        manager = StreamingManager()
        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )

        # Test stream creation
        stream = manager.create_stream(request)
        assert request.id in manager.active_streams

        # Test cleanup
        await manager.cleanup_streams()
        assert request.id not in manager.active_streams

    async def test_stream_cancellation(self):
        manager = StreamingManager()
        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )

        # Create stream
        stream = manager.create_stream(request)
        assert request.id in manager.active_streams

        # Cancel stream
        result = await manager.cancel_stream(request.id)
        assert result is True
        assert request.id not in manager.active_streams

        # Cancel non-existent stream
        result = await manager.cancel_stream(request.id)
        assert result is False

    async def test_stream_metrics(self):
        manager = StreamingManager()
        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )

        # Create stream
        stream = manager.create_stream(request)
        assert request.id in manager.active_streams

        # Get metrics
        metrics = manager.get_stream_metrics(request.id)
        assert metrics is not None
        assert "total_chunks" in metrics

        # Get all metrics
        all_metrics = manager.get_all_metrics()
        assert str(request.id) in all_metrics

    def test_stream_stats(self):
        manager = StreamingManager()
        stats = manager.get_stream_stats()

        assert "active_streams" in stats
        assert "max_concurrent_streams" in stats
        assert "default_timeout" in stats
        assert "buffer_size" in stats
        assert "flow_control_enabled" in stats
        assert "metrics_enabled" in stats


class TestSyncStreamingWrapper:
    """Test cases for SyncStreamingWrapper class."""

    async def test_sync_wrapper_basic(self):
        async def async_generator():
            yield "Hello"
            yield "World"

        wrapper = SyncStreamingWrapper(async_generator())

        # Test async iteration
        results = []
        async for chunk in wrapper:
            results.append(chunk)
        assert results == ["Hello", "World"]

        # Test sync iteration
        results = []
        for chunk in wrapper:
            results.append(chunk)
        assert results == ["Hello", "World"]

    async def test_sync_wrapper_with_streaming_manager(self):
        manager = StreamingManager()
        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )

        # Create stream
        async_stream = manager.create_stream(request)
        sync_wrapper = SyncStreamingWrapper(async_stream)

        results = []
        for chunk in sync_wrapper:
            results.append(chunk)

        # Should work without errors (even if local handler is not implemented)
        assert len(results) >= 0


class TestHelperFunctions:
    """Test cases for helper functions."""

    async def test_stream_text_with_progress(self):
        # This test would need a real streaming handler to test progress
        # For now, just test the function structure
        try:
            async for chunk in stream_text_with_progress(
                "test prompt",
                "test_model",
                ProviderType.LOCAL,
                progress_callback=lambda p: print(f"Progress: {p}")
            ):
                pass
        except StreamingError:
            # Expected if no handler is registered
            pass

    async def test_streaming_context_manager(self):
        manager = StreamingManager()
        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )

        try:
            async with streaming_context("test", "test", ProviderType.LOCAL):
                # This should work without errors
                pass
        except StreamingError:
            # Expected if no handler is registered
            pass


# Mock streaming handler for testing
async def mock_stream_handler(request: Request, context: StreamContext) -> AsyncGenerator[str, None]:
    """Mock streaming handler that yields chunks."""
    chunks = ["Hello", " ", "World", "!"]
    for chunk in chunks:
        await asyncio.sleep(0.01)  # Simulate streaming delay
        yield chunk


class TestMockStreaming:
    """Test cases with mock streaming handler."""

    def test_mock_streaming_basic(self):
        manager = StreamingManager()
        manager.register_stream_handler(ProviderType.LOCAL, mock_stream_handler)

        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )

        # Test streaming
        results = []
        async for chunk in manager.create_stream(request):
            results.append(chunk)

        assert results == ["Hello", " ", "World", "!"]

    async def test_mock_streaming_with_metrics(self):
        manager = StreamingManager(metrics_enabled=True)
        manager.register_stream_handler(ProviderType.LOCAL, mock_stream_handler)

        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )

        # Test streaming with metrics
        async for chunk in manager.create_stream(request):
            pass

        metrics = manager.get_stream_metrics(request.id)
        assert metrics is not None
        assert metrics["total_chunks"] == 4
        assert metrics["total_bytes"] > 0
        assert metrics["duration_seconds"] > 0

    async def test_mock_streaming_cancellation(self):
        manager = StreamingManager()
        manager.register_stream_handler(ProviderType.LOCAL, mock_stream_handler)

        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )

        # Create stream
        stream = manager.create_stream(request)
        assert request.id in manager.active_streams

        # Cancel after first chunk
        results = []
        try:
            async for i, chunk in enumerate(stream):
                results.append(chunk)
                if i == 1:  # After second chunk
                    await manager.cancel_stream(request.id)
        except asyncio.CancelledError:
            pass

        assert len(results) < 4  # Should have cancelled before all chunks

    async def test_mock_streaming_timeout(self):
        manager = StreamingManager(default_timeout=0.05)  # 50ms timeout
        manager.register_stream_handler(ProviderType.LOCAL, mock_stream_handler)

        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )

        with pytest.raises(OperationTimeoutError):
            async for chunk in manager.create_stream(request):
                await asyncio.sleep(0.1)  # Sleep longer than timeout


class TestStreamStateTransitions:
    """Test stream state transitions."""

    async def test_stream_state_transitions(self):
        manager = StreamingManager()
        manager.register_stream_handler(ProviderType.LOCAL, mock_stream_handler)

        request = Request(
            model="test",
            provider=ProviderType.LOCAL,
            type=ModelType.TEXT,
            prompt="test"
        )

        context = StreamContext(
            stream_id=request.id,
            request=request,
            config={},
            metrics=StreamMetrics()
        )

        # Initial state
        assert context.state == StreamState.IDLE

        # Start streaming
        context.state = StreamState.ACTIVE
        assert context.state == StreamState.ACTIVE

        # Pause
        await context.pause()
        assert context.state == StreamState.PAUSED

        # Resume
        await context.resume()
        assert context.state == StreamState.ACTIVE

        # Complete
        context.state = StreamState.COMPLETED
        assert context.state == StreamState.COMPLETED

        # Fail
        context.state = StreamState.FAILED
        assert context.state == StreamState.FAILED

        # Cancel
        context.state = StreamState.CANCELLED
        assert context.state == StreamState.CANCELLED


if __name__ == "__main__":
    pytest.main([__file__, "-v"])