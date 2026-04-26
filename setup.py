from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="biodl",
    version="1.0.0",
    author="Your Name",
    author_email="your@email.com",
    description="Deep Learning for Biology & AI in Drug Discovery — Teaching Package",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/YOUR_USERNAME/biodl",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.7",
    install_requires=[
        "numpy>=1.21",
        "pandas>=1.3",
        "matplotlib>=3.4",
        "seaborn>=0.11",
        "scikit-learn>=1.0",
    ],
    extras_require={
        "deep": ["tensorflow>=2.8"],
        "full": ["tensorflow>=2.8", "scipy>=1.7"],
    },
)
