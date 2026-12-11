from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent
README_PATH = ROOT / "README.md"
REQUIREMENTS_PATH = ROOT / "requirements.txt"

long_description = (
    README_PATH.read_text(encoding="utf-8")
    if README_PATH.exists()
    else "Projet Intro to AI - Analyse de politiques de confidentialité (OPP-115 & RGPD)"
)

if REQUIREMENTS_PATH.exists():
    install_requires = [
        line.strip()
        for line in REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
else:
    install_requires = [
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
    ]

setup(
    name="opp115-gdpr-ai-project",
    version="0.1.0",
    description="Intro to AI Final Project: Multi-label classification and GDPR vigilance clustering on OPP-115",
    long_description=long_description,
    long_description_content_type="text/markdown",
    python_requires=">=3.9",
    packages=find_packages(
        include=[
            "0_dataset",
            "0_dataset.*"
            "1_data_preparation",
            "1_data_preparation.*",
        ]
    ),
    py_modules=["config"],
    install_requires=install_requires,
    extras_require={
        "nlp": [
            "datasets>=2.14.0",
            "transformers>=4.35.0",
            "torch>=2.0.0",
        ],
        "viz": [
            "umap-learn>=0.5.4",
        ],
    }
)
