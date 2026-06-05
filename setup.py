from setuptools import Extension, setup
from Cython.Build import cythonize

extensions = [
    Extension(
        name="lobsim._engine",
        sources=["lobsim/_engine.pyx"],
        language="c",
    ),
]

setup(
    ext_modules=cythonize(
        extensions,
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
            "initializedcheck": False,
            "embedsignature": True,
        },
    ),
)
