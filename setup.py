from setuptools import find_namespace_packages, find_packages, setup


setup(
    name="dexgrasp-zlx",
    version="0.1.0",
    description="DexGrasp submission code and reproducibility entry points.",
    packages=(
        find_namespace_packages(include=["ActionDiffusion*", "dexgrasp*"])
        + find_packages(where="pytorch_kinematics", include=["pytorch_kinematics*"])
    ),
    package_dir={"pytorch_kinematics": "pytorch_kinematics/pytorch_kinematics"},
    package_data={"pytorch_kinematics": ["mjcf_parser/schema.xml"]},
    python_requires=">=3.8,<3.11",
)
