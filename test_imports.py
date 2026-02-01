import sys
import os

# Add project to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

print("Testing imports...")

try:
    from inferencekit.backends.redis_backend import RedisBackend
    print("Redis backend imported successfully")
except Exception as e:
    print(f"Error importing Redis backend: {e}")
    raise

try:
    from inferencekit import Model, Cache
    print("InferenceKit imports successful")
except Exception as e:
    print(f"Error importing InferenceKit: {e}")
    raise

try:
    from inferencekit.core.types import ModelType, ProviderType, Request, Response
    print("Core types imports successful")
except Exception as e:
    print(f"Error importing core types: {e}")
    raise

try:
    from inferencekit.providers.openai import OpenAIProvider
    print("OpenAI provider imports successful")
except Exception as e:
    print(f"Error importing OpenAI provider: {e}")
    raise

try:
    from inferencekit.backends.memory_backend import MemoryBackend
    print("Memory backend imports successful")
except Exception as e:
    print(f"Error importing memory backend: {e}")
    raise

try:
    from inferencekit.providers.ollama import OllamaProvider
    print("Ollama provider imports successful")
except Exception as e:
    print(f"Error importing Ollama provider: {e}")
    raise

try:
    from inferencekit.providers.anthropic import AnthropicProvider
    print("Anthropic provider imports successful")
except Exception as e:
    print(f"Error importing Anthropic provider: {e}")
    raise

try:
    from inferencekit.backends.redis_backend import RedisBackend
    print("Redis backend imports successful")
except Exception as e:
    print(f"Error importing Redis backend: {e}")
    raise

try:
    from inferencekit.monitoring.metrics import Metrics
    print("Metrics monitoring imports successful")
except Exception as e:
    print(f"Error importing metrics: {e}")
    raise

try:
    from inferencekit.monitoring.logger import Logger
    print("Logger monitoring imports successful")
except Exception as e:
    print(f"Error importing logger: {e}")
    raise

try:
    from inferencekit.monitoring.tracer import Tracer
    print("Tracer monitoring imports successful")
except Exception as e:
    print(f"Error importing tracer: {e}")
    raise

try:
    from inferencekit.config import Config
    print("Config module imports successful")
except Exception as e:
    print(f"Error importing config: {e}")
    raise

try:
    from inferencekit.core.router import Router
    print("Router module imports successful")
except Exception as e:
    print(f"Error importing router: {e}")
    raise

try:
    from inferencekit.core.streaming import StreamingManager
    print("Streaming module imports successful")
except Exception as e:
    print(f"Error importing streaming: {e}")
    raise

try:
    from inferencekit.utils.similarity import cosine_similarity, euclidean_distance
    print("Similarity utils imports successful")
except Exception as e:
    print(f"Error importing similarity: {e}")
    raise

try:
    from inferencekit.utils.costs import PRICING
    print("Costs utils imports successful")
except Exception as e:
    print(f"Error importing costs: {e}")
    raise

print("\nAll imports tested successfully!")