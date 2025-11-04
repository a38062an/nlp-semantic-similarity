from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", "r", encoding="utf-8") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="semantic-similarity-toolkit",
    version="0.1.0",
    author="Your Name",
    description="Production-ready semantic similarity toolkit with TF-IDF and Word2Vec",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/a38062an/nlp-semantic-similarity",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "semantic-similarity=cli.main:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
