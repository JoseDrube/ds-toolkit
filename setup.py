from setuptools import setup, find_packages

setup(
    name='ds_toolkit',
    version='1.0.0',
    packages=find_packages(),
    install_requires=[
        'pandas>=1.5.0',
        'numpy>=1.23.0',
        'matplotlib>=3.6.0',
        'seaborn>=0.12.0',
        'scikit-learn>=1.2.0',
        'scipy>=1.10.0',
        'joblib>=1.2.0',
    ],
    extras_require={
        'full': [
            'xgboost>=1.7.0',
            'shap>=0.41.0',
            'imbalanced-learn>=0.10.0',
            'category-encoders>=2.6.0',
            'pyarrow>=11.0.0',
        ]
    },
    author='Your Name',
    description='End-to-end DS toolkit for regression, classification and clustering',
    python_requires='>=3.8',
)
