from setuptools import Extension, setup
from Cython.Build import cythonize

extensions = [
    Extension(
        name="lobsim.engine._book",
        sources=["lobsim/engine/_book.pyx"],
        language="c++",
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
