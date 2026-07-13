from setuptools import setup, find_packages

setup(
    name="mini-langchain",
    version="0.1.0",
    description="A minimal LangChain-like framework for learning LLM application architecture",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "python-dotenv",
    ],
    extras_require={
        "gemini": ["google-genai"],
        "chromadb": ["chromadb"],
        "all": ["google-genai", "chromadb"],
    },
    python_requires=">=3.8",
)
