"""Setup for pytest-agents: pytest for AI agents."""

from setuptools import setup, find_packages

setup(
    name="pytest-agents",
    version="0.1.0",
    description="pytest for AI agents. Assert on tool calls, output format, step count, cost, and detect regressions.",
    long_description=open("README.md", encoding="utf-8").read() if __import__("os").path.exists("README.md") else "",
    long_description_content_type="text/markdown",
    author="pytest-agents contributors",
    license="MIT",
    url="https://github.com/pytest-agents/pytest-agents",
    packages=find_packages(exclude=["tests", "tests.*", "examples"]),
    python_requires=">=3.9",
    install_requires=[
        "pytest>=7.0",
    ],
    entry_points={
        "console_scripts": [
            "pytest-agents=pytest_agents.cli:main",
        ],
        "pytest11": [
            "agents=pytest_agents.plugin",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Framework :: Pytest",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Software Development :: Testing",
    ],
)
