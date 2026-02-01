import pytest
from inferencekit import Model, ModelConfig, ProviderConfig, ProviderType


@pytest.fixture
def test_config():
    return ModelConfig(
        provider=ProviderType.OPENAI,
        model_name="gpt-3.5-turbo",
        cache={
            "enabled": False,
            "max_size": 100,
            "similarity_threshold": 0.8,
            "ttl_seconds": 60
        },
        provider_config=ProviderConfig(
            api_key="dummy-key",
            timeout=1.0,
            max_retries=1
        ),
        temperature=0.7,
        max_tokens=10,
        top_p=1.0
    )


@pytest.mark.asyncio
async def test_model_initialization(test_config):
    """Test model initialization"""
    model = Model(test_config)
    await model.initialize()
    assert model is not None
    await model.shutdown()


@pytest.mark.asyncio
async def test_generate_text(test_config):
    """Test text generation"""
    model = Model(test_config)
    await model.initialize()

    try:
        response = await model.generate("Hello")
        assert response is not None
        assert len(response.content) > 0
    finally:
        await model.shutdown()


@pytest.mark.asyncio
async def test_batch_generate(test_config):
    """Test batch generation"""
    model = Model(test_config)
    await model.initialize()

    try:
        prompts = ["Hi", "Hello", "Hey"]
        response = await model.batch_generate(prompts)
        assert response is not None
        assert len(response.results) == 3
    finally:
        await model.shutdown()


@pytest.mark.asyncio
async def test_cache_functionality(test_config):
    """Test cache functionality"""
    test_config.cache["enabled"] = True
    model = Model(test_config)
    await model.initialize()

    try:
        # First request should populate cache
        response1 = await model.generate("Test prompt")

        # Similar request should hit cache
        response2 = await model.generate("Test prompt")

        # Cache stats should show entries
        stats = await model.get_cache_stats()
        assert stats["total_entries"] > 0
    finally:
        await model.shutdown()