from setuptools import setup, find_packages

setup(
    name="mini-langchain",
    version="0.1.0",
    description="A minimal LangChain-like framework for learning",
    packages=find_packages(),
    install_requires=[
        "numpy",
    ],
    python_requires=">=3.8",
)
