# Contributing to InferenceKit

We welcome contributions from the community! Whether you're reporting bugs, suggesting features, or submitting pull requests, your help is valuable.

## Code of Conduct

This project follows the [Contributor Covenant](https://www.contributor-covenant.org/). By participating, you agree to uphold this code.

## Development Setup

### Prerequisites

- Python 3.9+
- Poetry for dependency management

### Installation

1. **Fork and clone the repository:**
   ```bash
   git clone https://github.com/your-username/inferencekit.git
   cd inferencekit
   ```

2. **Install dependencies:**
   ```bash
   poetry install --with dev
   ```

3. **Set up pre-commit hooks:**
   ```bash
   poetry run pre-commit install
   ```

### Running Tests

```bash
# Run all tests
poetry run pytest

# Run tests with coverage
poetry run pytest --cov=inferencekit

# Run specific test file
poetry run pytest tests/test_specific.py

# Run tests in watch mode
poetry run pytest -f
```

### Code Quality

```bash
# Format code
poetry run black .
poetry run isort .

# Type checking
poetry run mypy inferencekit/

# Linting
poetry run ruff check inferencekit/ tests/

# Auto-fix linting issues
poetry run ruff check --fix inferencekit/ tests/
```

## Development Workflow

### 1. Create a Feature Branch

```bash
git checkout -b feature/your-feature-name
```

### 2. Make Your Changes

- Follow the existing code style
- Add tests for new functionality
- Update documentation if necessary
- Ensure all tests pass

### 3. Test Your Changes

```bash
poetry run pytest tests/ --cov=inferencekit
poetry run mypy inferencekit/
poetry run ruff check inferencekit/ tests/
poetry run black --check .
poetry run isort --check-only .
```

### 4. Submit a Pull Request

1. Push your changes to your fork
2. Create a pull request against the `main` branch
3. Fill out the pull request template
4. Wait for review and feedback

## Architecture Overview

InferenceKit is organized into several main components:

### Core
- `Model`: Main model class for inference
- `Router`: Intelligent routing between providers
- `SemanticCache`: Caching with semantic similarity

### Backends
- `MemoryBackend`: In-memory storage
- `RedisBackend`: Redis-based storage
- `SQLiteBackend`: SQLite-based persistent storage

### Providers
- `OpenAIProvider`: OpenAI API integration
- `AnthropicProvider`: Anthropic API integration
- `LocalProvider`: Local model inference
- `OllamaProvider`: Ollama server integration

### Monitoring
- `MetricsCollector`: Performance metrics
- `Logger`: Structured logging
- `Tracer`: Distributed tracing

### Configuration
- `Config`: Main configuration class
- `ConfigLoader`: Configuration loading
- `ConfigValidator`: Configuration validation

## Adding New Providers

1. **Create a new provider class** in `inferencekit/providers/`
2. **Implement the required interface** (`make_request`, `initialize`, `shutdown`)
3. **Add the provider to the `ProviderType` enum** in `types.py`
4. **Update the `ProviderConfig` model** if needed
5. **Add tests** for the new provider
6. **Update documentation**

## Adding New Backends

1. **Create a new backend class** in `inferencekit/backends/`
2. **Implement the required interface** (`save_request`, `save_response`, etc.)
3. **Update the backend factory** if needed
4. **Add tests** for the new backend
5. **Update documentation**

## Testing Guidelines

### Unit Tests
- Test individual components in isolation
- Use mocking for external dependencies
- Test both success and error cases

### Integration Tests
- Test components working together
- Use real dependencies when possible
- Test with actual API endpoints (with caution)

### Test Structure
```python
class TestYourComponent:
    """Test your component."""

    def test_basic_functionality(self):
        """Test basic functionality."""
        # Your test code here

    def test_error_handling(self):
        """Test error handling."""
        # Your test code here

    @pytest.mark.asyncio
    async def test_async_functionality(self):
        """Test async functionality."""
        # Your async test code here
```

## Documentation

- Update docstrings for new code
- Add examples to the README.md
- Update API documentation if needed
- Ensure all public APIs are documented

## Release Process

1. **Update version** in `pyproject.toml`
2. **Update changelog** in `CHANGELOG.md`
3. **Create release branch** if needed
4. **Run tests** and ensure everything passes
5. **Build package** with `poetry build`
6. **Publish to PyPI** with `poetry publish`
7. **Create GitHub release**

## Security

- Never commit API keys or secrets
- Use environment variables for configuration
- Follow security best practices for dependencies
- Report security vulnerabilities privately

## Community

- Join our [Discord server](https://discord.gg/your-server)
- Follow us on [Twitter](https://twitter.com/your-twitter)
- Check out our [GitHub Discussions](https://github.com/your-org/inferencekit/discussions)

## License

By contributing to InferenceKit, you agree that your contributions will be licensed under the MIT License.

## Getting Help

- Check the [documentation](https://inferencekit.readthedocs.io/)
- Search existing [issues](https://github.com/your-org/inferencekit/issues)
- Ask questions in [discussions](https://github.com/your-org/inferencekit/discussions)
- Join our community channels

---

**Thank you for contributing to InferenceKit!**

Your contributions help make AI development more accessible and powerful for everyone.