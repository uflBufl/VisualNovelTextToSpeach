import sys

from setuptools import Extension, setup

extensions = []
if sys.platform == "win32":
    extensions.append(Extension("vntts._windows_crash", ["vntts/_windows_crash.c"]))

setup(ext_modules=extensions)
