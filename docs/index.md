# InferenceKit Documentation

Welcome to the InferenceKit documentation!

## Overview

InferenceKit is a comprehensive AI inference toolkit that provides unified access to multiple AI providers with advanced features like caching, routing, and monitoring.

## Getting Started

### Installation

```bash
pip install inferencekit
```

### Quick Start

```python
from inferencekit import Router, ModelConfig, ProviderConfig
from inferencekit.types import ProviderType

# Configure and initialize
config = ModelConfig(
    provider=ProviderType.OPENAI,
    model_name="text-davinci-003",
    provider_config=ProviderConfig(api_key="your-api-key")
)

router = Router([config])
await router.initialize()

# Generate text
response = await router.generate("Hello, how are you?")
print(response.content)

# Shutdown
await router.shutdown()
```

## API Reference

### Core Classes

#### Router
Main class for handling model routing and orchestration.

#### Model
Main model class for handling AI model inference.

#### StreamingManager
Handles streaming responses from providers.

#### Config
Main configuration class for InferenceKit.

### Monitoring

#### MetricsCollector
Collects performance and usage metrics.

#### Logger
Structured logging utility.

#### Tracer
Distributed tracing utility.

## Configuration

### Environment Variables

```bash
export INFERENCEKIT_ENVIRONMENT=production
export INFERENCEKIT_LOG_LEVEL=INFO
export INFERENCEKIT_PROVIDERS_OPENAI_API_KEY=your-key
```

### Configuration File

Create `inferencekit.yaml`:

```yaml
project_name: InferenceKit
models:
  - provider: openai
    model_name: text-davinci-003
    provider_config:
      api_key: your-key
```

## Examples

See the [examples directory](examples/) for comprehensive usage examples.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.

## Support

For support and questions:
- Create an issue on GitHub
- Check the documentation
- Join our community forum

## License

This project is licensed under the MIT License - see the LICENSE file for details.