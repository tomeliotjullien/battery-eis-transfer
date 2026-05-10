from setuptools import setup, find_packages

setup(
    name="battery-eis-transfer",
    version="0.1.0",
    description="Battery EIS transfer learning pipeline",
    author="Tom Jullien",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy",
        "pandas",
        "scikit-learn",
        "torch",
        "matplotlib",
        "joblib",
    ],
)
