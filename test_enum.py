import asyncio
from inferencekit import Model, Cache
from inferencekit.core.types import ModelConfig, ProviderConfig, ProviderType, CacheConfig, ModelType

print("ModelType values:")
for member in ModelType:
    print(f"  {member.name}: {member.value}")

print("\nModelType.TEXT:")
print(f"  name: {ModelType.TEXT.name}")
print(f"  value: {ModelType.TEXT.value}")
print(f"  type: {type(ModelType.TEXT)}")

print("\nModelType.TEXT_GENERATION:")
print(f"  name: {ModelType.TEXT_GENERATION.name}")
print(f"  value: {ModelType.TEXT_GENERATION.value}")
print(f"  type: {type(ModelType.TEXT_GENERATION)}")

print("\nComparison:")
print(f"  ModelType.TEXT == ModelType.TEXT: {ModelType.TEXT == ModelType.TEXT}")
print(f"  ModelType.TEXT == ModelType.TEXT_GENERATION: {ModelType.TEXT == ModelType.TEXT_GENERATION}")