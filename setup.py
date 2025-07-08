from setuptools import setup

setup(
    name='autodidax',
    version='1.0',
    packages=['autodidax'],
    install_requires=[
        'numpy',
    ],
    extras_require={
        'test': ['pytest'],
    },
)
