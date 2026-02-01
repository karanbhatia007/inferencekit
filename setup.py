"""
Setup script for InferenceKit.
Provides compatibility with pip install.
"""

from setuptools import setup, find_packages
import os
import sys

# Get version from pyproject.toml
def get_version():
    import toml
    with open("pyproject.toml", "r") as f:
        config = toml.load(f)
    return config["tool"]["poetry"]["version"]

# Read the README file
def read_file(filename):
    with open(os.path.join(os.path.dirname(__file__), filename), encoding="utf-8") as f:
        return f.read()

# Get requirements from pyproject.toml
def get_requirements():
    import toml
    with open("pyproject.toml", "r") as f:
        config = toml.load(f)

    deps = []

    # Core dependencies
    deps.extend(config["tool"]["poetry"]["dependencies"].keys())

    # Remove python dependency
    deps = [d for d in deps if not d.startswith("python")]

    return deps

setup(
    name="inferencekit-core",
    version=get_version(),
    description="A comprehensive AI inference kit with multi-provider support, caching, and monitoring.",
    long_description=read_file("README.md"),
    long_description_content_type="text/markdown",
    author="Karan Bhatia",
    author_email="karanbhatiakb@gmail.com",
    url="https://github.com/karanbhatia007/inferencekit",
    packages=find_packages(exclude=["tests", "examples"]),
    python_requires=">=3.9",
    install_requires=get_requirements(),
    extras_require={
        "openai": ["openai"],
        "anthropic": ["anthropic"],
        "cohere": ["cohere"],
        "huggingface": ["huggingface_hub"],
        "dev": [
            "pytest>=7.4.0",
            "pytest-asyncio>=0.21.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "mypy>=1.0.0",
            "pre-commit>=3.0.0",
            "bandit>=1.7.0",
            "safety>=2.3.0"
        ]
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords=[
        "ai", "inference", "openai", "anthropic", "llama", "ollama", "caching",
        "routing", "monitoring", "async", "ai-sdk"
    ],
    project_urls={
        "Bug Reports": "https://github.com/your-org/inferencekit/issues",
        "Source": "https://github.com/your-org/inferencekit",
        "Documentation": "https://inferencekit.readthedocs.io/",
    },
    zip_safe=False,
    include_package_data=True,
)