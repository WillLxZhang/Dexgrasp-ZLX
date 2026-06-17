from setuptools import find_namespace_packages, setup


setup(
    name="dexgrasp-zlx",
    version="0.1.0",
    description="DexGrasp submission code and reproducibility entry points.",
    packages=find_namespace_packages(include=["ActionDiffusion*", "dexgrasp*"]),
    python_requires=">=3.8,<3.11",
)
