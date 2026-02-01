"""
Comprehensive test suite for InferenceKit.
Tests all components and functionality.
"""

import asyncio
import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch, AsyncMock

from inferencekit import Config, Model, Router, StreamingManager
from inferencekit.types import (
    ModelType,
    ProviderType,
    Request,
    Response,
    ProviderConfig,
    ModelConfig,
    CacheConfig,
)
from inferencekit.backends import MemoryBackend, RedisBackend, SQLiteBackend
from inferencekit.providers import OpenAIProvider, AnthropicProvider, LocalProvider, OllamaProvider
from inferencekit.core import SemanticCache
from inferencekit.exceptions import (
    ModelNotFoundError,
    ProviderError,
    AuthenticationError,
    RateLimitError,
    InvalidRequestError,
    ConnectionError,
    TimeoutError,
    BackendError,
    StreamingError,
)


class TestTypes:
    """Test type definitions and models."""

    def test_request_model(self):
        """Test Request model."""
        request = Request(
            model="text-davinci-003",
            provider=ProviderType.OPENAI,
            type=ModelType.TEXT_GENERATION,
            prompt="Test prompt",
            parameters={"temperature": 0.7},
            metadata={"source": "test"},
        )

        assert request.model == "text-davinci-003"
        assert request.provider == ProviderType.OPENAI
        assert request.type == ModelType.TEXT_GENERATION
        assert request.prompt == "Test prompt"
        assert request.parameters == {"temperature": 0.7}
        assert request.metadata == {"source": "test"}
        assert request.id is not None
        assert request.created_at is not None

    def test_response_model(self):
        """Test Response model."""
        response = Response(
            request_id="test-id",
            content="Test response",
            metadata={"status": "success"},
        )

        assert response.request_id == "test-id"
        assert response.content == "Test response"
        assert response.metadata == {"status": "success"}
        assert response.created_at is not None

    def test_provider_config(self):
        """Test ProviderConfig model."""
        config = ProviderConfig(
            api_key="test-key",
            base_url="https://api.test.com",
            timeout=30.0,
            max_retries=5,
        )

        assert config.api_key == "test-key"
        assert config.base_url == "https://api.test.com"
        assert config.timeout == 30.0
        assert config.max_retries == 5

    def test_model_config(self):
        """Test ModelConfig model."""
        config = ModelConfig(
            provider=ProviderType.OPENAI,
            model_name="text-davinci-003",
            cache=CacheConfig(enabled=True, max_size=1000),
            provider_config=ProviderConfig(api_key="test-key"),
            temperature=0.7,
            max_tokens=1000,
        )

        assert config.provider == ProviderType.OPENAI
        assert config.model_name == "text-davinci-003"
        assert config.cache.enabled is True
        assert config.cache.max_size == 1000
        assert config.provider_config.api_key == "test-key"
        assert config.temperature == 0.7
        assert config.max_tokens == 1000


class TestMemoryBackend:
    """Test MemoryBackend implementation."""

    def test_memory_backend_basic(self):
        """Test basic MemoryBackend functionality."""
        backend = MemoryBackend(CacheConfig())

        # Test request storage
        request = Request(model="test", provider=ProviderType.OPENAI, type=ModelType.TEXT_GENERATION, prompt="test")
        backend.save_request(request)
        assert backend.list_requests() == [{
            "id": str(request.id),
            "model": "test",
            "provider": "openai",
            "type": "text-generation",
            "prompt": "test",
            "parameters": {},
            "metadata": {},
            "created_at": request.created_at.isoformat()
        }]

        # Test response storage
        response = Response(request_id=str(request.id), content="test response")
        backend.save_response(str(request.id), response)
        assert backend.list_requests() == [{
            "id": str(request.id),
            "model": "test",
            "provider": "openai",
            "type": "text-generation",
            "prompt": "test",
            "parameters": {},
            "metadata": {},
            "created_at": request.created_at.isoformat()
        }]

        # Test retrieval
        assert backend.get_request(str(request.id)) == request
        assert backend.get_response(str(request.id)) == response

        # Test deletion
        backend.delete_request(str(request.id))
        backend.delete_response(str(request.id))
        assert backend.get_request(str(request.id)) is None
        assert backend.get_response(str(request.id)) is None

    def test_memory_backend_search(self):
        """Test MemoryBackend search functionality."""
        backend = MemoryBackend(CacheConfig())

        # Add multiple requests
        requests = [
            Request(model="test1", provider=ProviderType.OPENAI, type=ModelType.TEXT_GENERATION, prompt=f"test {i}")
            for i in range(5)
        ]

        for req in requests:
            backend.save_request(req)

        # Test search
        results = backend.search_requests("test 3")
        assert len(results) == 1
        assert results[0]["prompt"] == "test 3"

        # Test limit
        results = backend.search_requests("test", limit=2)
        assert len(results) == 2

    def test_memory_backend_stats(self):
        """Test MemoryBackend statistics."""
        backend = MemoryBackend(CacheConfig())

        # Test stats
        assert backend.get_stats() == {"requests": 0, "responses": 0}

        # Add data and test stats
        request = Request(model="test", provider=ProviderType.OPENAI, type=ModelType.TEXT_GENERATION, prompt="test")
        backend.save_request(request)
        assert backend.get_stats() == {"requests": 1, "responses": 0}

        response = Response(request_id=str(request.id), content="test response")
        backend.save_response(str(request.id), response)
        assert backend.get_stats() == {"requests": 1, "responses": 1}


class TestRedisBackend:
    """Test RedisBackend implementation."""

    @pytest.mark.asyncio
    async def test_redis_backend_basic(self):
        """Test basic RedisBackend functionality."""
        # Mock Redis connection
        with patch("inferencekit.backends.redis_backend.aioredis.create_redis_pool") as mock_redis:
            mock_pool = Mock()
            mock_redis.return_value = mock_pool

            backend = RedisBackend(CacheConfig(), ProviderConfig(api_key="test"))
            await backend.initialize()

            # Test request storage
            request = Request(model="test", provider=ProviderType.OPENAI, type=ModelType.TEXT_GENERATION, prompt="test")
            await backend.save_request(request)
            mock_pool.set.assert_called()

            # Test response storage
            response = Response(request_id=str(request.id), content="test response")
            await backend.save_response(str(request.id), response)
            mock_pool.set.assert_called()

            # Test retrieval
            mock_pool.get.return_value = request.model_dump()
            retrieved_request = await backend.get_request(str(request.id))
            assert retrieved_request.model == "test"

            mock_pool.get.return_value = response.model_dump()
            retrieved_response = await backend.get_response(str(request.id))
            assert retrieved_response.content == "test response"

            await backend.shutdown()

    @pytest.mark.asyncio
    async def test_redis_backend_errors(self):
        """Test RedisBackend error handling."""
        # Mock Redis connection failure
        with patch("inferencekit.backends.redis_backend.aioredis.create_redis_pool") as mock_redis:
            mock_redis.side_effect = Exception("Connection failed")

            backend = RedisBackend(CacheConfig(), ProviderConfig(api_key="test"))
            with pytest.raises(ConnectionError):
                await backend.initialize()


class TestSQLiteBackend:
    """Test SQLiteBackend implementation."""

    @pytest.mark.asyncio
    async def test_sqlite_backend_basic(self):
        """Test basic SQLiteBackend functionality."""
        # Create temporary database
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            backend = SQLiteBackend(CacheConfig(), ProviderConfig(base_url=db_path))

            await backend.initialize()

            # Test request storage
            request = Request(model="test", provider=ProviderType.OPENAI, type=ModelType.TEXT_GENERATION, prompt="test")
            await backend.save_request(request)

            # Test response storage
            response = Response(request_id=str(request.id), content="test response")
            await backend.save_response(str(request.id), response)

            # Test retrieval
            retrieved_request = await backend.get_request(str(request.id))
            assert retrieved_request.model == "test"

            retrieved_response = await backend.get_response(str(request.id))
            assert retrieved_response.content == "test response"

            await backend.shutdown()

    @pytest.mark.asyncio
    async def test_sqlite_backend_search(self):
        """Test SQLiteBackend search functionality."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            backend = SQLiteBackend(CacheConfig(), ProviderConfig(base_url=db_path))

            await backend.initialize()

            # Add multiple requests
            requests = [
                Request(model=f"test{i}", provider=ProviderType.OPENAI, type=ModelType.TEXT_GENERATION, prompt=f"test {i}")
                for i in range(5)
            ]

            for req in requests:
                await backend.save_request(req)

            # Test search
            results = await backend.search_requests("test 3")
            assert len(results) == 1
            assert results[0]["prompt"] == "test 3"

            # Test limit
            results = await backend.search_requests("test", limit=2)
            assert len(results) == 2

            await backend.shutdown()


class TestOpenAIProvider:
    """Test OpenAIProvider implementation."""

    @pytest.mark.asyncio
    async def test_openai_provider_basic(self):
        """Test basic OpenAIProvider functionality."""
        # Mock aiohttp session
        with patch("inferencekit.providers.openai.aiohttp.ClientSession") as mock_session:
            mock_response = Mock()
            mock_response.json.return_value = {
                "choices": [{"text": "test response"}],
                "model": "text-davinci-003",
                "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}
            }
            mock_response.status = 200
            mock_session.return_value.post.return_value.__aenter__.return_value = mock_response

            provider = OpenAIProvider(ProviderConfig(api_key="test-key"))
            await provider.initialize()

            # Test text generation
            request = Request(
                model="text-davinci-003",
                provider=ProviderType.OPENAI,
                type=ModelType.TEXT_GENERATION,
                prompt="test prompt",
            )
            response = await provider.make_request(request)

            assert response.content == "test response"
            assert response.metadata["model"] == "text-davinci-003"
            assert response.metadata["usage"]["total_tokens"] == 15

            await provider.shutdown()

    @pytest.mark.asyncio
    async def test_openai_provider_errors(self):
        """Test OpenAIProvider error handling."""
        # Test authentication error
        with patch("inferencekit.providers.openai.aiohttp.ClientSession") as mock_session:
            mock_response = Mock()
            mock_response.status = 401
            mock_session.return_value.post.return_value.__aenter__.return_value = mock_response

            provider = OpenAIProvider(ProviderConfig(api_key="test-key"))
            await provider.initialize()

            request = Request(
                model="text-davinci-003",
                provider=ProviderType.OPENAI,
                type=ModelType.TEXT_GENERATION,
                prompt="test prompt",
            )

            with pytest.raises(AuthenticationError):
                await provider.make_request(request)

            await provider.shutdown()

        # Test rate limit error
        with patch("inferencekit.providers.openai.aiohttp.ClientSession") as mock_session:
            mock_response = Mock()
            mock_response.status = 429
            mock_session.return_value.post.return_value.__aenter__.return_value = mock_response

            provider = OpenAIProvider(ProviderConfig(api_key="test-key"))
            await provider.initialize()

            with pytest.raises(RateLimitError):
                await provider.make_request(request)

            await provider.shutdown()


class TestAnthropicProvider:
    """Test AnthropicProvider implementation."""

    @pytest.mark.asyncio
    async def test_anthropic_provider_basic(self):
        """Test basic AnthropicProvider functionality."""
        # Mock aiohttp session
        with patch("inferencekit.providers.anthropic.aiohttp.ClientSession") as mock_session:
            mock_response = Mock()
            mock_response.json.return_value = {
                "content": "test response",
                "model": "claude-3-haiku-20240307",
                "usage": {"input_tokens": 5, "output_tokens": 10}
            }
            mock_response.status = 200
            mock_session.return_value.post.return_value.__aenter__.return_value = mock_response

            provider = AnthropicProvider(ProviderConfig(api_key="test-key"))
            await provider.initialize()

            # Test text generation
            request = Request(
                model="claude-3-haiku-20240307",
                provider=ProviderType.ANTHROPIC,
                type=ModelType.TEXT_GENERATION,
                prompt="test prompt",
            )
            response = await provider.make_request(request)

            assert response.content == "test response"
            assert response.metadata["model"] == "claude-3-haiku-20240307"

            await provider.shutdown()


class TestLocalProvider:
    """Test LocalProvider implementation."""

    @pytest.mark.asyncio
    async def test_local_provider_ollama(self):
        """Test LocalProvider with Ollama."""
        # Mock subprocess
        with patch("inferencekit.providers.local.subprocess") as mock_subprocess:
            mock_process = Mock()
            mock_process.communicate.return_value = (b"test response", b"")
            mock_process.returncode = 0
            mock_subprocess.create_subprocess_exec.return_value = mock_process

            provider = LocalProvider(ProviderConfig(api_key="ollama"))
            await provider.initialize()

            # Test text generation
            request = Request(
                model="llama2",
                provider=ProviderType.LOCAL,
                type=ModelType.TEXT_GENERATION,
                prompt="test prompt",
            )
            response = await provider.make_request(request)

            assert response.content == "test response"

            await provider.shutdown()

    @pytest.mark.asyncio
    async def test_local_provider_model_check(self):
        """Test LocalProvider model checking."""
        # Mock subprocess for model checking
        with patch("inferencekit.providers.local.subprocess") as mock_subprocess:
            mock_process = Mock()
            mock_process.communicate.return_value = (b"llama2
dolphin", b"")
            mock_process.returncode = 0
            mock_subprocess.create_subprocess_exec.return_value = mock_process

            provider = LocalProvider(ProviderConfig(api_key="ollama"))
            await provider.initialize()

            # Test model availability
            assert await provider._check_ollama_model("llama2") is True
            assert await provider._check_ollama_model("unknown") is False

            await provider.shutdown()


class TestOllamaProvider:
    """Test OllamaProvider implementation."""

    @pytest.mark.asyncio
    async def test_ollama_provider_basic(self):
        """Test basic OllamaProvider functionality."""
        # Mock aiohttp session
        with patch("inferencekit.providers.ollama.aiohttp.ClientSession") as mock_session:
            mock_response = Mock()
            mock_response.json.return_value = {
                "response": "test response",
                "model": "llama2",
                "usage": {"prompt_tokens": 5, "completion_tokens": 10}
            }
            mock_response.status = 200
            mock_session.return_value.post.return_value.__aenter__.return_value = mock_response

            provider = OllamaProvider(ProviderConfig(base_url="http://localhost:11434"))
            await provider.initialize()

            # Test text generation
            request = Request(
                model="llama2",
                provider=ProviderType.OPENAI,  # Should be ProviderType.OLLAMA in real usage
                type=ModelType.TEXT_GENERATION,
                prompt="test prompt",
            )
            response = await provider.make_request(request)

            assert response.content == "test response"
            assert response.metadata["model"] == "llama2"

            await provider.shutdown()


class TestModel:
    """Test Model class implementation."""

    @pytest.mark.asyncio
    async def test_model_basic(self):
        """Test basic Model functionality."""
        # Mock provider
        mock_provider = Mock()
        mock_provider.make_request.return_value = Response(
            request_id="test-id",
            content="test response",
            metadata={"model": "test"}
        )

        # Mock backend
        mock_backend = Mock()
        mock_backend.save_request.return_value = None
        mock_backend.save_response.return_value = None

        config = ModelConfig(
            provider=ProviderType.OPENAI,
            model_name="test",
            provider_config=ProviderConfig(api_key="test-key"),
        )

        model = Model(config)
        model.provider = mock_provider
        model.backend = mock_backend

        await model.initialize()

        # Test generate
        response = await model.generate("test prompt")
        assert response.content == "test response"

        # Verify interactions
        mock_provider.make_request.assert_called()
        mock_backend.save_request.assert_called()
        mock_backend.save_response.assert_called()

        await model.shutdown()

    @pytest.mark.asyncio
    async def test_model_caching(self):
        """Test Model caching functionality."""
        # Mock provider and cache
        mock_provider = Mock()
        mock_provider.make_request.return_value = Response(
            request_id="test-id",
            content="test response",
            metadata={"model": "test"}
        )

        mock_cache = Mock()
        mock_cache.find_similar.return_value = Mock(
            best_match=Mock(response=Response(request_id="test-id", content="cached response")),
            best_score=0.95
        )

        config = ModelConfig(
            provider=ProviderType.OPENAI,
            model_name="test",
            provider_config=ProviderConfig(api_key="test-key"),
        )

        model = Model(config)
        model.provider = mock_provider
        model.cache = mock_cache

        await model.initialize()

        # Test cache hit
        response = await model.generate("test prompt")
        assert response.content == "cached response"
        mock_provider.make_request.assert_not_called()

        # Test cache miss
        mock_cache.find_similar.return_value = Mock(
            best_match=None,
            best_score=0.5
        )
        response = await model.generate("new prompt")
        assert response.content == "test response"
        mock_provider.make_request.assert_called()

        await model.shutdown()


class TestRouter:
    """Test Router class implementation."""

    @pytest.mark.asyncio
    async def test_router_basic(self):
        """Test basic Router functionality."""
        # Create mock models
        model1 = Mock()
        model1.config.model_name = "model1"
        model1.generate.return_value = Response(
            request_id="test-id",
            content="response from model1",
            metadata={"model": "model1"}
        )

        model2 = Mock()
        model2.config.model_name = "model2"
        model2.generate.return_value = Response(
            request_id="test-id",
            content="response from model2",
            metadata={"model": "model2"}
        )

        # Create router
        router = Router([
            ModelConfig(provider=ProviderType.OPENAI, model_name="model1"),
            ModelConfig(provider=ProviderType.OPENAI, model_name="model2"),
        ])

        router._model_instances = {"model1": model1, "model2": model2}

        await router.initialize()

        # Test generate
        response = await router.generate("test prompt", model="model1")
        assert response.content == "response from model1"
        model1.generate.assert_called()

        # Test chat
        response = await router.chat([{"role": "user", "content": "test"}], model="model2")
        assert response.content == "response from model2"
        model2.generate.assert_called()

        await router.shutdown()

    @pytest.mark.asyncio
    async def test_router_routing_strategy(self):
        """Test Router routing strategies."""
        model1 = Mock()
        model1.config.model_name = "model1"
        model1.get_provider_limits.return_value = True

        model2 = Mock()
        model2.config.model_name = "model2"
        model2.get_provider_limits.return_value = True

        router = Router([
            ModelConfig(provider=ProviderType.OPENAI, model_name="model1"),
            ModelConfig(provider=ProviderType.OPENAI, model_name="model2"),
        ], routing_strategy=Router.RoutingStrategy.ROUND_ROBIN)

        router._model_instances = {"model1": model1, "model2": model2}

        await router.initialize()

        # Test round-robin routing
        response1 = await router.generate("test prompt", model="model1")
        response2 = await router.generate("test prompt", model="model2")

        # Test failover routing
        router.routing_strategy = Router.RoutingStrategy.FAILOVER
        response3 = await router.generate("test prompt", model="model1")

        await router.shutdown()


class TestStreamingManager:
    """Test StreamingManager implementation."""

    @pytest.mark.asyncio
    async def test_streaming_manager_basic(self):
        """Test basic StreamingManager functionality."""
        manager = StreamingManager()

        # Mock stream handler
        async def mock_handler(request, timeout):
            yield "chunk1"
            yield "chunk2"
            yield "chunk3"

        manager.register_stream_handler(ProviderType.OPENAI, mock_handler)

        # Test streaming
        request = Request(
            model="test",
            provider=ProviderType.OPENAI,
            type=ModelType.TEXT_GENERATION,
            prompt="test prompt",
        )

        chunks = []
        async for chunk in manager.create_stream(request):
            chunks.append(chunk)

        assert chunks == ["chunk1", "chunk2", "chunk3"]

    @pytest.mark.asyncio
    async def test_streaming_manager_errors(self):
        """Test StreamingManager error handling."""
        manager = StreamingManager()

        # Mock stream handler that raises error
        async def error_handler(request, timeout):
            yield "chunk1"
            raise Exception("Stream error")

        manager.register_stream_handler(ProviderType.OPENAI, error_handler)

        request = Request(
            model="test",
            provider=ProviderType.OPENAI,
            type=ModelType.TEXT_GENERATION,
            prompt="test prompt",
        )

        with pytest.raises(StreamingError):
            async for chunk in manager.create_stream(request):
                pass


class TestSemanticCache:
    """Test SemanticCache implementation."""

    @pytest.mark.asyncio
    async def test_semantic_cache_basic(self):
        """Test basic SemanticCache functionality."""
        cache = SemanticCache(CacheConfig(enabled=True, max_size=100, similarity_threshold=0.8))

        # Test adding entries
        request1 = Request(model="test", provider=ProviderType.OPENAI, type=ModelType.TEXT_GENERATION, prompt="test prompt")
        response1 = Response(request_id="test-id", content="test response")
        cache.add_entry(request1, response1)

        request2 = Request(model="test", provider=ProviderType.OPENAI, type=ModelType.TEXT_GENERATION, prompt="another prompt")
        response2 = Response(request_id="test-id2", content="another response")
        cache.add_entry(request2, response2)

        # Test finding similar
        similar = cache.find_similar(request1)
        assert similar.best_score is not None
        assert similar.best_match is not None

        # Test cache stats
        stats = cache.get_stats()
        assert stats["size"] == 2
        assert stats["hits"] == 0
        assert stats["misses"] == 0

        # Test clearing cache
        cache.clear()
        assert cache.get_stats()["size"] == 0


class TestExceptions:
    """Test exception classes."""

    def test_model_not_found_error(self):
        """Test ModelNotFoundError."""
        with pytest.raises(ModelNotFoundError):
            raise ModelNotFoundError("Model not found")

    def test_provider_error(self):
        """Test ProviderError."""
        with pytest.raises(ProviderError):
            raise ProviderError("Provider error")

    def test_authentication_error(self):
        """Test AuthenticationError."""
        with pytest.raises(AuthenticationError):
            raise AuthenticationError("Authentication failed")

    def test_rate_limit_error(self):
        """Test RateLimitError."""
        with pytest.raises(RateLimitError):
            raise RateLimitError("Rate limit exceeded")

    def test_invalid_request_error(self):
        """Test InvalidRequestError."""
        with pytest.raises(InvalidRequestError):
            raise InvalidRequestError("Invalid request")

    def test_connection_error(self):
        """Test ConnectionError."""
        with pytest.raises(ConnectionError):
            raise ConnectionError("Connection failed")

    def test_timeout_error(self):
        """Test TimeoutError."""
        with pytest.raises(TimeoutError):
            raise TimeoutError("Request timed out")

    def test_backend_error(self):
        """Test BackendError."""
        with pytest.raises(BackendError):
            raise BackendError("Backend error")

    def test_streaming_error(self):
        """Test StreamingError."""
        with pytest.raises(StreamingError):
            raise StreamingError("Streaming error")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])