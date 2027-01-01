#!/usr/bin/env python
from datetime import datetime
from io import BytesIO
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import Any
import unittest
import urllib
import urllib.request
import warnings
from zipfile import ZipFile

import numexpr
import numpy as np
import numpy.typing as npt
from pandas import concat, DataFrame

from asammdf import MDF, Signal, SUPPORTED_VERSIONS
from asammdf.blocks.utils import MdfException
from asammdf.blocks.v4_blocks import EventBlock
from asammdf.mdf import SearchMode

from .utils import cycles, generate_arrays_test_file, generate_test_file

SUPPORTED_VERSIONS = tuple(version for version in SUPPORTED_VERSIONS if "4.20" > version >= "3.20")  # type: ignore[misc]

CHANNEL_LEN = 100000


@unittest.skipIf(os.getenv("NO_NET_ACCESS"), "Test requires Internet access")
class TestMDF(unittest.TestCase):
    tempdir_demo: tempfile.TemporaryDirectory[str]
    tempdir_array: tempfile.TemporaryDirectory[str]
    tempdir_general: tempfile.TemporaryDirectory[str]
    tempdir: tempfile.TemporaryDirectory[str]

    def test_measurement(self) -> None:
        self.assertTrue(MDF)

    @classmethod
    def setUpClass(cls) -> None:
        url = "https://github.com/danielhrisca/asammdf/files/4078993/test.demo.zip"
        urllib.request.urlretrieve(url, "test.zip")

        cls.tempdir_demo = tempfile.TemporaryDirectory()
        cls.tempdir_general = tempfile.TemporaryDirectory()
        cls.tempdir = tempfile.TemporaryDirectory()
        cls.tempdir_array = tempfile.TemporaryDirectory()

        ZipFile(r"test.zip").extractall(cls.tempdir_demo.name)
        Path("test.zip").unlink()
        for version in ("3.30", "4.10"):
            generate_test_file(cls.tempdir_general.name, version)

        generate_arrays_test_file(cls.tempdir_array.name)

    def test_mdf_header(self) -> None:
        mdf = BytesIO(b"M" * 100)
        with self.assertRaises(MdfException):
            MDF(mdf)

        mdf.close()

    def test_wrong_header_version(self) -> None:
        mdf = BytesIO(
            b"MDF     AAAA    amdf500d\x00\x00\x00\x00\x9f\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
        )
        with self.assertRaises(MdfException):
            MDF(mdf)

        mdf.close()

    def test_read(self) -> None:
        print("MDF read big files")
        for input_file in Path(TestMDF.tempdir_general.name).iterdir():
            print(input_file)

            equal = True

            for inp in (input_file, BytesIO(input_file.read_bytes())):
                with MDF(inp) as mdf:
                    for i, group in enumerate(mdf.groups):
                        v: npt.NDArray[Any]
                        if i == 0:
                            v = np.ones(cycles, dtype=np.uint64)
                            for j in range(1, 20):
                                vals = mdf.get(group=i, index=j, samples_only=True)[0]
                                if not np.array_equal(vals, v * (j - 1)):
                                    equal = False
                        elif i == 1:
                            v = np.ones(cycles, dtype=np.int64)
                            for j in range(1, 20):
                                vals = mdf.get(group=i, index=j, samples_only=True)[0]
                                if not np.array_equal(vals, v * (j - 1) - 0.5):
                                    equal = False
                        elif i == 2:
                            v = np.arange(cycles, dtype=np.int64) / 100.0
                            form = "{} * sin(v)"
                            for j in range(1, 20):
                                vals = mdf.get(group=i, index=j, samples_only=True)[0]
                                f = form.format(j - 1)
                                if not np.array_equal(vals, numexpr.evaluate(f)):
                                    equal = False
                        elif i == 3:
                            v = np.ones(cycles, dtype=np.int64)
                            form = "({} * v -0.5) / 1"
                            for j in range(1, 20):
                                f = form.format(j - 1)
                                vals = mdf.get(group=i, index=j, samples_only=True)[0]
                                if not np.array_equal(vals, numexpr.evaluate(f)):
                                    equal = False
                        elif i == 4:
                            for j in range(1, 20):
                                target = np.array([f"Channel {j} sample {k}".encode("ascii") for k in range(cycles)])
                                vals = mdf.get(group=i, index=j + 1, samples_only=True)[0]
                                cond = np.array_equal(vals, target)
                                if not cond:
                                    print(i, j, vals, target, len(vals), len(target))
                                self.assertTrue(cond)

                        elif i == 5:
                            v = np.ones(cycles, dtype=np.dtype("(8,)u1"))
                            for j in range(1, 20):
                                target = v * j
                                vals = mdf.get(group=i, index=j + 1, samples_only=True)[0]
                                cond = np.array_equal(vals, target)
                                if not cond:
                                    print(i, j, vals, target, len(vals), len(target))
                                self.assertTrue(cond)

                        elif i == 6:
                            for j in range(1, 20):
                                target = np.array([b"Value %d" % j for _ in range(cycles)])
                                vals = mdf.get(group=i, index=j + 1, samples_only=True)[0]
                                cond = np.array_equal(vals, target)
                                if not cond:
                                    print(i, j, vals, target, len(vals), len(target))
                                self.assertTrue(cond)

                if isinstance(inp, BytesIO):
                    inp.close()
            self.assertTrue(equal)

    def test_read_arrays(self) -> None:
        print("MDF read big array files")
        for input_file in Path(TestMDF.tempdir_array.name).iterdir():
            print(input_file)

            equal = True

            for inp in (input_file, BytesIO(input_file.read_bytes())):
                with MDF(inp) as mdf:
                    mdf.configure(read_fragment_size=8000)

                    for i, group in enumerate(mdf.groups):
                        if i == 0:
                            samples_list = [
                                np.ones((cycles, 2, 3), dtype=np.uint64),
                                np.ones((cycles, 2), dtype=np.uint64),
                                np.ones((cycles, 3), dtype=np.uint64),
                            ]

                            for j in range(1, 20):
                                types: list[npt.DTypeLike] = [
                                    (f"Channel_{j}", "(2, 3)<u8"),
                                    (f"channel_{j}_Y_axis", "(2, )<u8"),
                                    (f"channel_{j}_X_axis", "(3, )<u8"),
                                ]
                                dtype = np.dtype(types)

                                vals = mdf.get(f"Channel_{j}", group=i, samples_only=True)[0]
                                arrays = [arr * j for arr in samples_list]
                                target = np.rec.fromarrays(arrays, dtype=dtype)
                                if not np.array_equal(vals, target):
                                    equal = False
                                    raise Exception

                        elif i == 1:
                            samples = np.ones((cycles, 2, 3), dtype=np.uint64)
                            axis_0 = np.ones((cycles, 2), dtype=np.uint64)
                            axis_1 = np.ones((cycles, 3), dtype=np.uint64)

                            for j in range(1, 20):
                                types = [(f"Channel_{j}", "(2, 3)<u8")]
                                dtype = np.dtype(types)

                                vals = mdf.get(f"Channel_{j}", group=i, samples_only=True)[0]
                                arrays = [samples * j]
                                target = np.rec.fromarrays(arrays, dtype=dtype)
                                if not np.array_equal(vals, target):
                                    equal = False
                                    raise Exception

                        elif i == 2:
                            samples_list = [
                                np.ones(cycles, dtype=np.uint8),
                                np.ones(cycles, dtype=np.uint16),
                                np.ones(cycles, dtype=np.uint32),
                                np.ones(cycles, dtype=np.uint64),
                                np.ones(cycles, dtype=np.int8),
                                np.ones(cycles, dtype=np.int16),
                                np.ones(cycles, dtype=np.int32),
                                np.ones(cycles, dtype=np.int64),
                            ]

                            for j in range(1, 20):
                                types = [
                                    (f"struct_{j}_channel_0", np.uint8),
                                    (f"struct_{j}_channel_1", np.uint16),
                                    (f"struct_{j}_channel_2", np.uint32),
                                    (f"struct_{j}_channel_3", np.uint64),
                                    (f"struct_{j}_channel_4", np.int8),
                                    (f"struct_{j}_channel_5", np.int16),
                                    (f"struct_{j}_channel_6", np.int32),
                                    (f"struct_{j}_channel_7", np.int64),
                                ]
                                dtype = np.dtype(types)

                                vals = mdf.get(f"Channel_{j}", group=i, samples_only=True)[0]
                                arrays = [arr * j for arr in samples_list]
                                target = np.rec.fromarrays(arrays, dtype=dtype)
                                if not np.array_equal(vals, target):
                                    equal = False
                                    print(target)
                                    print(vals)
                                    raise Exception

                if isinstance(inp, BytesIO):
                    inp.close()

            self.assertTrue(equal)

    def test_read_demo(self) -> None:
        print("MDF read tests")

        mdf_files = [file for file in Path(TestMDF.tempdir_demo.name).iterdir() if file.suffix in (".mdf", ".mf4")]

        signals = [file for file in Path(TestMDF.tempdir_demo.name).iterdir() if file.suffix == ".npy"]

        for file in mdf_files:
            print(file)

            for inp in (file, BytesIO(file.read_bytes())):
                with MDF(inp, use_display_names=True) as input_file:
                    for signal in signals:
                        name = signal.stem
                        target = np.load(signal)
                        values = input_file.get(name, *input_file.whereis(name)[0]).samples

                        self.assertTrue(np.array_equal(target, values))

                if isinstance(inp, BytesIO):
                    inp.close()

    def test_convert(self) -> None:
        print("MDF convert big files tests")

        for out in SUPPORTED_VERSIONS:
            for input_file in Path(TestMDF.tempdir_general.name).iterdir():
                for compression in (0, 1, 2):
                    print(input_file, out, compression)

                    with MDF(input_file) as mdf:
                        mdf.configure(read_fragment_size=8000)
                        converted = mdf.convert(out)
                        outfile = converted.save(
                            Path(TestMDF.tempdir.name) / f"tmp_convert_{out}",
                            overwrite=True,
                            compression=compression,
                        )
                        converted.close()

                    equal = True

                    with MDF(outfile) as mdf:
                        mdf.configure(read_fragment_size=8000)

                        for i, group in enumerate(mdf.groups):
                            v: npt.NDArray[Any]
                            if i == 0:
                                v = np.ones(cycles, dtype=np.uint64)
                                for j in range(1, 20):
                                    vals = mdf.get(group=i, index=j, samples_only=True)[0]
                                    if not np.array_equal(vals, v * (j - 1)):
                                        equal = False
                                        print(outfile)
                                        print(vals, len(vals))
                                        print(v * (j - 1), len(v))

                                        raise Exception
                            elif i == 1:
                                v = np.ones(cycles, dtype=np.int64)
                                for j in range(1, 20):
                                    vals = mdf.get(group=i, index=j, samples_only=True)[0]
                                    if not np.array_equal(vals, v * (j - 1) - 0.5):
                                        equal = False
                                        raise Exception
                            elif i == 2:
                                v = np.arange(cycles, dtype=np.int64) / 100.0
                                form = "{} * sin(v)"
                                for j in range(1, 20):
                                    vals = mdf.get(group=i, index=j, samples_only=True)[0]
                                    f = form.format(j - 1)
                                    if not np.array_equal(vals, numexpr.evaluate(f)):
                                        equal = False
                                        raise Exception
                            elif i == 3:
                                v = np.ones(cycles, dtype=np.int64)
                                form = "({} * v -0.5) / 1"
                                for j in range(1, 20):
                                    f = form.format(j - 1)
                                    vals = mdf.get(group=i, index=j, samples_only=True)[0]
                                    if not np.array_equal(vals, numexpr.evaluate(f)):
                                        equal = False
                                        target = numexpr.evaluate(f)
                                        print(i, j, vals, target, len(vals), len(target))
                                        raise Exception
                            elif i == 4:
                                for j in range(1, 20):
                                    target = np.array(
                                        [f"Channel {j} sample {k}".encode("ascii") for k in range(cycles)]
                                    )
                                    vals = mdf.get(group=i, index=j + 1, samples_only=True)[0]
                                    cond = np.array_equal(vals, target)
                                    if not cond:
                                        print(i, j, vals, target, len(vals), len(target))
                                        raise Exception
                                    self.assertTrue(cond)

                            elif i == 5:
                                v = np.ones(cycles, dtype=np.dtype("(8,)u1"))
                                for j in range(1, 20):
                                    target = v * j
                                    vals = mdf.get(group=i, index=j + 1, samples_only=True)[0]
                                    cond = np.array_equal(vals, target)
                                    if not cond:
                                        print(i, j, vals, target, len(vals), len(target))
                                        raise Exception
                                    self.assertTrue(cond)

                            elif i == 6:
                                for j in range(1, 20):
                                    target = np.array([b"Value %d" % j for _ in range(cycles)])
                                    vals = mdf.get(group=i, index=j + 1, samples_only=True)[0]
                                    cond = np.array_equal(vals, target)
                                    if not cond:
                                        print(i, j, vals, target, len(vals), len(target))
                                        raise Exception
                                    self.assertTrue(cond)

                    self.assertTrue(equal)

    def test_convert_demo(self) -> None:
        print("MDF convert demo tests")

        mdf_files = [file for file in Path(TestMDF.tempdir_demo.name).iterdir() if file.suffix in (".mdf", ".mf4")]

        signals = [file for file in Path(TestMDF.tempdir_demo.name).iterdir() if file.suffix == ".npy"]

        for file in mdf_files:
            for inp in (file, BytesIO(file.read_bytes())):
                with MDF(inp, use_display_names=True) as input_file:
                    for out in SUPPORTED_VERSIONS:
                        print(file, out, type(inp))

                    converted = input_file.convert(out)
                    outfile = converted.save(Path(TestMDF.tempdir_demo.name) / "tmp", overwrite=True)
                    converted.close()

                    with MDF(outfile, use_display_names=True) as mdf:
                        for signal in signals:
                            name = signal.stem
                            target = np.load(signal)
                            values = mdf.get(name, *mdf.whereis(name)[0]).samples

                            self.assertTrue(np.array_equal(target, values))

                if isinstance(inp, BytesIO):
                    inp.close()

    def test_cut(self) -> None:
        print("MDF cut big files tests")

        for input_file in Path(TestMDF.tempdir_general.name).iterdir():
            for whence in (0, 1):
                for compression in (0, 1, 2):
                    mdf = MDF(input_file)

                    mdf.configure(read_fragment_size=8000)
                    cut = mdf.cut(stop=-1, whence=whence, include_ends=False)
                    outfile0 = cut.save(Path(TestMDF.tempdir.name) / "tmp0", overwrite=True)
                    cut.close()

                    mdf.configure(read_fragment_size=8000)
                    cut = mdf.cut(stop=105, whence=whence, include_ends=False)
                    outfile1 = cut.save(Path(TestMDF.tempdir.name) / "tmp1", overwrite=True)
                    cut.close()

                    mdf.configure(read_fragment_size=8000)
                    cut = mdf.cut(start=105.1, stop=201, whence=whence, include_ends=False)
                    outfile2 = cut.save(Path(TestMDF.tempdir.name) / "tmp2", overwrite=True)
                    cut.close()

                    mdf.configure(read_fragment_size=8000)
                    cut = mdf.cut(start=201.1, whence=whence, include_ends=False)
                    outfile3 = cut.save(Path(TestMDF.tempdir.name) / "tmp3", overwrite=True)
                    cut.close()

                    mdf.configure(read_fragment_size=8000)
                    cut = mdf.cut(start=7000, whence=whence, include_ends=False)
                    outfile4 = cut.save(Path(TestMDF.tempdir.name) / "tmp4", overwrite=True)
                    cut.close()

                    concatenated = MDF.concatenate(
                        [outfile0, outfile1, outfile2, outfile3, outfile4],
                        version=mdf.version,
                        sync=bool(whence),
                    )

                    outfile = concatenated.save(
                        Path(TestMDF.tempdir.name) / "tmp_cut",
                        overwrite=True,
                        compression=compression,
                    )

                    mdf.close()
                    concatenated.close()

                    with MDF(outfile) as mdf:
                        for i, group in enumerate(mdf.groups):
                            v: npt.NDArray[Any]
                            if i == 0:
                                v = np.ones(cycles, dtype=np.uint64)
                                for j in range(1, 20):
                                    vals = mdf.get(group=i, index=j, samples_only=True)[0]
                                    cond = np.array_equal(vals, v * (j - 1))
                                    if not cond:
                                        print(i, j, vals, v * (j - 1), len(vals), len(v))
                                    self.assertTrue(cond)
                            elif i == 1:
                                v = np.ones(cycles, dtype=np.int64)
                                for j in range(1, 20):
                                    vals = mdf.get(group=i, index=j, samples_only=True)[0]
                                    cond = np.array_equal(vals, v * (j - 1) - 0.5)
                                    if not cond:
                                        print(vals, v * (j - 1) - 0.5, len(vals), len(v))
                                    self.assertTrue(cond)
                            elif i == 2:
                                v = np.arange(cycles, dtype=np.int64) / 100.0
                                form = "{} * sin(v)"
                                for j in range(1, 20):
                                    vals = mdf.get(group=i, index=j, samples_only=True)[0]
                                    f = form.format(j - 1)
                                    target = numexpr.evaluate(f)
                                    cond = np.array_equal(vals, target)
                                    if not cond:
                                        print(i, j, vals, target, len(vals), len(target))
                                    self.assertTrue(cond)
                            elif i == 3:
                                v = np.ones(cycles, dtype=np.int64)
                                form = "({} * v -0.5) / 1"
                                for j in range(1, 20):
                                    f = form.format(j - 1)
                                    vals = mdf.get(group=i, index=j, samples_only=True)[0]
                                    target = numexpr.evaluate(f)
                                    cond = np.array_equal(vals, target)
                                    if not cond:
                                        print(i, j, vals, target, len(vals), len(target))
                                    self.assertTrue(cond)
                            elif i == 4:
                                for j in range(1, 20):
                                    target = np.array(
                                        [f"Channel {j} sample {k}".encode("ascii") for k in range(cycles)]
                                    )
                                    vals = mdf.get(group=i, index=j + 1, samples_only=True)[0]
                                    cond = np.array_equal(vals, target)
                                    if not cond:
                                        print(i, j, vals, target, len(vals), len(target))
                                    self.assertTrue(cond)

                            elif i == 5:
                                v = np.ones(cycles, dtype=np.dtype("(8,)u1"))
                                for j in range(1, 20):
                                    target = v * j
                                    vals = mdf.get(group=i, index=j + 1, samples_only=True)[0]
                                    cond = np.array_equal(vals, target)
                                    if not cond:
                                        print(i, j, vals, target, len(vals), len(target))
                                    self.assertTrue(cond)

                            elif i == 6:
                                for j in range(1, 20):
                                    target = np.array([b"Value %d" % j for _ in range(cycles)])
                                    vals = mdf.get(group=i, index=j + 1, samples_only=True)[0]
                                    cond = np.array_equal(vals, target)
                                    if not cond:
                                        print(i, j, vals, target, len(vals), len(target))
                                    self.assertTrue(cond)

    def test_cut_arrays(self) -> None:
        print("MDF cut big array files")
        for input_file in Path(TestMDF.tempdir_array.name).iterdir():
            for whence in (0, 1):
                print(input_file, whence)

                mdf = MDF(input_file)

                mdf.configure(read_fragment_size=8000)
                cut = mdf.cut(stop=105.5, whence=whence, include_ends=False)
                outfile1 = cut.save(Path(TestMDF.tempdir.name) / "tmp1", overwrite=True)
                cut.close()

                cut = mdf.cut(start=105.5, stop=201.5, whence=whence, include_ends=False)
                outfile2 = cut.save(Path(TestMDF.tempdir.name) / "tmp2", overwrite=True)
                cut.close()

                cut = mdf.cut(start=201.5, whence=whence, include_ends=False)
                outfile3 = cut.save(Path(TestMDF.tempdir.name) / "tmp3", overwrite=True)
                cut.close()

                concatenated = MDF.concatenate([outfile1, outfile2, outfile3], mdf.version)
                outfile = concatenated.save(Path(TestMDF.tempdir.name) / "tmp_cut", overwrite=True)

                mdf.close()
                concatenated.close()

                equal = True

                with MDF(outfile) as mdf:
                    mdf.configure(read_fragment_size=8000)

                    for i, group in enumerate(mdf.groups):
                        if i == 0:
                            samples_list = [
                                np.ones((cycles, 2, 3), dtype=np.uint64),
                                np.ones((cycles, 2), dtype=np.uint64),
                                np.ones((cycles, 3), dtype=np.uint64),
                            ]

                            for j in range(1, 20):
                                types: list[npt.DTypeLike] = [
                                    (f"Channel_{j}", "(2, 3)<u8"),
                                    (f"channel_{j}_Y_axis", "(2, )<u8"),
                                    (f"channel_{j}_X_axis", "(3, )<u8"),
                                ]
                                dtype = np.dtype(types)

                                vals = mdf.get(f"Channel_{j}", group=i, samples_only=True)[0]
                                arrays = [arr * j for arr in samples_list]
                                target = np.rec.fromarrays(arrays, dtype=dtype)
                                if not np.array_equal(vals, target):
                                    equal = False
                                    print(
                                        i,
                                        j,
                                        len(target),
                                        len(vals),
                                        vals,
                                        target,
                                        sep="\n\n",
                                    )
                                    raise Exception

                        elif i == 1:
                            samples = np.ones((cycles, 2, 3), dtype=np.uint64)
                            axis_0 = np.ones((cycles, 2), dtype=np.uint64)
                            axis_1 = np.ones((cycles, 3), dtype=np.uint64)

                            for j in range(1, 20):
                                types = [(f"Channel_{j}", "(2, 3)<u8")]
                                dtype = np.dtype(types)

                                vals = mdf.get(f"Channel_{j}", group=i, samples_only=True)[0]
                                arrays = [samples * j]
                                target = np.rec.fromarrays(arrays, dtype=dtype)
                                if not np.array_equal(vals, target):
                                    equal = False
                                    raise Exception

                        elif i == 2:
                            samples_list = [
                                np.ones(cycles, dtype=np.uint8),
                                np.ones(cycles, dtype=np.uint16),
                                np.ones(cycles, dtype=np.uint32),
                                np.ones(cycles, dtype=np.uint64),
                                np.ones(cycles, dtype=np.int8),
                                np.ones(cycles, dtype=np.int16),
                                np.ones(cycles, dtype=np.int32),
                                np.ones(cycles, dtype=np.int64),
                            ]

                            for j in range(1, 20):
                                types = [
                                    (f"struct_{j}_channel_0", np.uint8),
                                    (f"struct_{j}_channel_1", np.uint16),
                                    (f"struct_{j}_channel_2", np.uint32),
                                    (f"struct_{j}_channel_3", np.uint64),
                                    (f"struct_{j}_channel_4", np.int8),
                                    (f"struct_{j}_channel_5", np.int16),
                                    (f"struct_{j}_channel_6", np.int32),
                                    (f"struct_{j}_channel_7", np.int64),
                                ]
                                dtype = np.dtype(types)

                                vals = mdf.get(f"Channel_{j}", group=i, samples_only=True)[0]
                                arrays = [arr * j for arr in samples_list]
                                target = np.rec.fromarrays(arrays, dtype=dtype)
                                if not np.array_equal(vals, target):
                                    equal = False
                                    raise Exception

            self.assertTrue(equal)

    def test_cut_demo(self) -> None:
        print("MDF cut demo tests")

        mdf_files = [file for file in Path(TestMDF.tempdir_demo.name).iterdir() if file.suffix in (".mdf", ".mf4")]

        signals = [file for file in Path(TestMDF.tempdir_demo.name).iterdir() if file.suffix == ".npy"]

        for file in mdf_files:
            print(file)

            for inp in (file, BytesIO(file.read_bytes())):
                with MDF(inp, use_display_names=True) as input_file:
                    for whence in (0, 1):
                        print(file, whence)

                        cut = input_file.cut(stop=2, whence=whence, include_ends=False)
                        outfile1 = cut.save(Path(TestMDF.tempdir.name) / "tmp1", overwrite=True)
                        cut.close()

                        cut = input_file.cut(start=2, stop=6, whence=whence, include_ends=False)
                        outfile2 = cut.save(Path(TestMDF.tempdir.name) / "tmp2", overwrite=True)
                        cut.close()

                        cut = input_file.cut(start=6, whence=whence, include_ends=False)
                        outfile3 = cut.save(Path(TestMDF.tempdir.name) / "tmp3", overwrite=True)
                        cut.close()

                        concatenated = MDF.concatenate(
                            [outfile1, outfile2, outfile3],
                            version=input_file.version,
                            use_display_names=True,
                        )

                        outfile = concatenated.save(Path(TestMDF.tempdir.name) / "tmp", overwrite=True)

                        print("OUT", outfile)
                        concatenated.close()

                        with MDF(outfile, use_display_names=True) as mdf2:
                            for signal in signals:
                                target = np.load(signal)
                                sig = mdf2.get(signal.stem, *mdf2.whereis(signal.stem)[0])
                                timestamps = input_file.get(signal.stem, *input_file.whereis(signal.stem)[0]).timestamps

                                self.assertTrue(np.array_equal(sig.samples, target))
                                self.assertTrue(np.array_equal(timestamps, sig.timestamps))

                if isinstance(inp, BytesIO):
                    inp.close()

    def test_concatenate_keeps_groups_aligned(self) -> None:
        def make() -> MDF:
            # two groups with different rasters that start and end together
            mdf = MDF()
            mdf.append(Signal(np.arange(3, dtype="f8"), np.linspace(0, 1, 3), name="slow"))
            mdf.append(Signal(np.arange(6, dtype="f8"), np.linspace(0, 1, 6), name="fast"))
            return mdf

        for direct_timestamp_continuation in (False, True):
            with self.subTest(direct_timestamp_continuation=direct_timestamp_continuation):
                with make() as first, make() as second:
                    merged = MDF.concatenate(
                        [first, second], sync=False, direct_timestamp_continuation=direct_timestamp_continuation
                    )
                    with merged:
                        slow, fast = merged.select(["slow", "fast"])

                np.testing.assert_allclose(slow.timestamps[3:], [1.2, 1.7, 2.2])
                np.testing.assert_allclose(fast.timestamps[6:], np.linspace(1.2, 2.2, 6))

    def test_events_of_all_files(self) -> None:
        t = np.arange(3.0)
        # column storage has a group for each channel
        for columnar, output_columnar in ((False, False), (True, False), (False, True)):
            files = []
            for i, names in enumerate(("yz", "zy")):
                mdf = MDF(version="4.20", columnar_storage=columnar)
                mdf.append([Signal(t, t, name="x"), Signal(t, t, name="x")], common_timebase=True)
                mdf.append([Signal(t, t, name=name) for name in names], common_timebase=True)
                mdf.start_time = datetime(2026, 12, 1, 12, 0, 10 * i)
                # events of the channel z, of the second x with the first event as range start,
                # of the group of z and of the file with a range that has links in both directions
                x, z = mdf.whereis("x")[1], mdf.whereis("z")[0]
                for value, scopes in ((1, [z]), (2, [x]), (3, [z[0]]), (4, []), (5, [])):
                    event = EventBlock(sync_base=value, **{f"scope_{j}_addr": 0 for j in range(len(scopes))})
                    event.scopes.extend(scopes)
                    mdf.events.append(event)
                for index, range_start, range_type in ((1, 0, 2), (3, 4, 1), (4, 3, 2)):
                    mdf.events[index].range_start = range_start
                    mdf.events[index].range_type = range_type
                files.append(mdf)

            for function, order, offsets in (
                (MDF.concatenate, files, (0, 10)),
                (MDF.concatenate, files[::-1], (10, 13)),
                (MDF.stack, files[::-1], (10, 0)),
            ):
                with self.subTest(
                    columnar=columnar, output=output_columnar, function=function.__name__, offsets=offsets
                ):
                    with function(order, version="4.20", columnar_storage=output_columnar) as mdf:
                        path = mdf.save(Path(TestMDF.tempdir.name) / "events", overwrite=True)
                    times, scopes = [], []
                    with MDF(path) as mdf:
                        for i, offset in enumerate(offsets):
                            copy = i if function == MDF.stack else 0
                            x, z = mdf.whereis("x")[2 * copy + 1], mdf.whereis("z")[copy]
                            group = list(mdf.virtual_groups)[2 * copy + 1]
                            times += [offset + value for value in range(1, 6)]
                            scopes += [[z], [x], [group], [], []]
                        np.testing.assert_allclose([event.value for event in mdf.events], times)
                        self.assertEqual([event.scopes for event in mdf.events], scopes)
                        range_starts = [event.range_start for event in mdf.events]
                        self.assertEqual(range_starts, [None, 0, None, 4, 3, None, 5, None, 9, 8])

                    with function(order, version="3.30") as mdf:
                        triggers = [(trigger["group"], trigger["time"]) for trigger in mdf.iter_get_triggers()]
                    expected = []
                    for i, offset in enumerate(offsets):
                        first = 2 * i if function == MDF.stack else 0
                        expected += [(first, offset + value) for value in (2, 4, 5)]
                        expected += [(first + 1, offset + value) for value in (1, 3, 4, 5)]
                    np.testing.assert_allclose(sorted(triggers), sorted(expected))
            for mdf in files:
                mdf.close()

    def test_events_of_cut_files(self) -> None:
        def event_times(mdf: MDF) -> list[float]:
            if mdf.version < "4.00":
                return [trigger["time"] for trigger in mdf.iter_get_triggers()]
            return [event.value for event in mdf.events]

        t = np.arange(10.0)
        paths = {}
        with MDF(version="4.10") as mdf:
            mdf.append(Signal(t, t, name="x"))
            mdf.append(Signal(t, t, name="y"))
            # 1400000000 * 1e-9 is slightly above 1.4, the last event is the end of a range from the first one,
            # which has the scope of both
            mdf.events.append(EventBlock(sync_base=1, range_type=1, scope_0_addr=0))
            mdf.events[0].scopes.append(1)
            mdf.events.append(EventBlock(sync_base=1400000000, sync_factor=1e-9))
            mdf.events.append(EventBlock(sync_base=8, range_type=2))
            mdf.events[1].parent = mdf.events[2].range_start = 0
            for version in ("3.30", "4.10"):
                paths[version] = mdf.convert(version).save(Path(TestMDF.tempdir.name) / "cut_events", overwrite=True)

        for version, options, kwargs in (
            ("3.30", {}, {}),
            ("3.30", {"time_from_zero": True}, {}),
            ("4.10", {}, {}),
            ("4.10", {"time_from_zero": True}, {}),
            ("4.10", {"inplace": True}, {}),
            ("4.10", {}, {"add_array_components": False}),
        ):
            with (
                self.subTest(version=version, options=options, kwargs=kwargs),
                MDF(paths[version], **kwargs) as first,
                MDF(paths[version], **kwargs) as second,
            ):
                parts = [first.cut(stop=1.4, **options), second.cut(start=5, **options)]
                np.testing.assert_allclose(event_times(parts[0]), [1, 1.4])
                np.testing.assert_allclose(event_times(parts[1]), [3 if "time_from_zero" in options else 8])
                joined = MDF.concatenate(parts, version="4.10")
                np.testing.assert_allclose(event_times(joined), [1, 1.4, 8])
                triggers = joined.convert("3.30").iter_get_triggers()
                self.assertEqual([trigger["group"] for trigger in triggers], [1, 1, 1])
                if parts[1].version >= "4.00":
                    self.assertEqual(parts[1].events[0].range_type, 0)

    def test_events_of_arrays_and_structures(self) -> None:
        t, values = np.arange(3.0), np.ones((3, 2))
        curve = np.rec.fromarrays([values, values], dtype=[("curve", "<f8", (2,)), ("axis", "<f8", (2,))])
        frame = np.zeros(3, dtype=[("frame.id", "<u2"), ("frame.data", "u1")])
        names = ["curve", "frame.id", "tail"]
        with MDF() as file:
            signals = [Signal(curve, t, name="curve"), Signal(frame, t, name="frame"), Signal(t, t, name="tail")]
            file.append(signals, common_timebase=True)
            for i, name in enumerate(names):
                event = EventBlock(sync_base=i, sync_factor=0.1, scope_0_addr=0)
                event.scopes.append(file.whereis(name)[0])
                file.events.append(event)
            file.events.append(EventBlock(sync_base=3, sync_factor=0.1))

            for function, offsets in ((MDF.concatenate, (0, 3)), (MDF.stack, (0, 0))):
                with self.subTest(function=function.__name__):
                    with function([file, file], version="4.10") as mdf:
                        scopes = [mdf.get_channel_name(gp, ch) for event in mdf.events for gp, ch in event.scopes]
                    self.assertEqual(scopes, names * 2)

                    # arrays and structures have their own group in MDF 3
                    with function([file, file], version="3.30") as mdf:
                        triggers = [(trigger["group"], trigger["time"]) for trigger in mdf.iter_get_triggers()]
                        groups = np.array_split(np.arange(len(mdf.groups)), 2 if function == MDF.stack else 1)
                        expected = []
                        for i, offset in enumerate(offsets):
                            copy = i if function == MDF.stack else 0
                            expected += [(mdf.whereis(name)[copy][0], offset + j / 10) for j, name in enumerate(names)]
                            expected += [(group, offset + 0.3) for group in groups[copy]]
                    np.testing.assert_allclose(sorted(triggers), sorted(expected))

    def test_concatenate_channel_with_other_data_type(self) -> None:
        first, second = MDF(), MDF()
        first.append(Signal(np.arange(3, dtype="f8"), np.arange(3.0), name="x"))
        second.append(Signal(np.arange(3, dtype="i8"), np.arange(3.0, 6.0), name="x"))
        with first, second, self.assertRaisesRegex(MdfException, "channel x has data type int64 instead of float64"):
            MDF.concatenate([first, second])

    @unittest.skipIf(sys.platform != "win32", "skip for unix for now")
    def test_filter(self) -> None:
        print("MDF read tests")

        mdf_files = [file for file in Path(TestMDF.tempdir_demo.name).iterdir() if file.suffix in (".mdf", ".mf4")]

        signals = {file.stem: file for file in Path(TestMDF.tempdir_demo.name).iterdir() if file.suffix == ".npy"}

        for file in mdf_files:
            print(file)

            for inp in (file, BytesIO(file.read_bytes())):
                with MDF(inp, use_display_names=True) as input_file:
                    names = [ch.name for gp in input_file.groups for ch in gp.channels[1:]]

                    channels_nr = np.random.randint(1, len(names) + 1)

                    channel_list = random.sample(names, channels_nr)

                    filtered_mdf = input_file.filter(channel_list)

                    target_names = set(filtered_mdf.channels_db)

                    self.assertFalse(set(channel_list) - (target_names - {"time"}))

                    for name in channel_list:
                        target = np.load(signals[name])
                        filtered = filtered_mdf.get(name)
                        self.assertTrue(np.array_equal(target, filtered.samples))

                    filtered_mdf.close()

                if isinstance(inp, BytesIO):
                    inp.close()

    def test_select(self) -> None:
        print("MDF select tests")

        mdf_files = [file for file in Path(TestMDF.tempdir_demo.name).iterdir() if file.suffix in (".mdf", ".mf4")]

        signals = {file.stem: file for file in Path(TestMDF.tempdir_demo.name).iterdir() if file.suffix == ".npy"}

        for file in mdf_files:
            print(file)

            for inp in (file, BytesIO(file.read_bytes())):
                with MDF(inp, use_display_names=True) as input_file:
                    names = [ch.name for gp in input_file.groups for ch in gp.channels[1:]]

                    input_file.configure(read_fragment_size=200)

                    channels_nr = np.random.randint(1, len(names) + 1)
                    channel_list = random.sample(names, channels_nr)

                    selected_signals = input_file.select(channel_list)

                    target_names = {s.name for s in selected_signals}

                    self.assertFalse(set(target_names) - set(channel_list))

                    for name, sig in zip(channel_list, selected_signals, strict=False):
                        target = np.load(signals[name])
                        self.assertTrue(np.array_equal(target, sig.samples))

                if isinstance(inp, BytesIO):
                    inp.close()

    def test_scramble(self) -> None:
        print("MDF scramble tests")

        for input_file in Path(TestMDF.tempdir_demo.name).iterdir():
            if input_file.suffix.lower() in (".mdf", ".mf4"):
                scrambled = MDF.scramble(input_file)
                self.assertTrue(scrambled)
                Path(scrambled).unlink()

    def test_save_to_open_file(self) -> None:
        t = np.arange(5, dtype="f8")
        for version in ("3.30", "4.10"):
            with self.subTest(version=version):
                with MDF(version=version) as mdf:
                    mdf.append(Signal(t, t, name="s0"))
                    path = mdf.save(Path(TestMDF.tempdir.name) / "save_to_open_file", overwrite=True)

                with MDF(path) as mdf:
                    for i in (1, 2, 3):
                        mdf.append(Signal(t * i, t, name=f"s{i}"))
                        mdf.save(path, overwrite=True)

                with MDF(path) as mdf:
                    self.assertEqual(len(mdf.groups), 4)
                    np.testing.assert_array_equal(mdf.get("s3").samples, t * 3, strict=True)

                path.unlink()

    def test_iter_groups(self) -> None:
        dfs = [
            DataFrame(
                {
                    f"df_{i}_column_0": np.ones(5) * i,
                    f"df_{i}_column_1": np.arange(5) * i,
                }
            )
            for i in range(5)
        ]

        mdf = MDF()
        for df in dfs:
            mdf.append(df)

        for i, mdf_df in enumerate(mdf.iter_groups()):
            self.assertTrue(mdf_df.equals(dfs[i]))

        mdf.close()

    def test_stack_master_only_group(self) -> None:
        t = np.arange(5, dtype="f8")
        layouts = {"first": [None, 1], "middle": [0, None, 2], "last": [0, None]}
        for version in ("3.30", "4.10"):
            for position, layout in layouts.items():
                with MDF(version=version) as mdf:
                    if version == "3.30":
                        for index in layout:
                            if index is None:
                                # channel group with only the master channel
                                mdf.append(DataFrame(index=t))
                            else:
                                mdf.append(Signal(t * index, t, name=f"s{index}"))
                    else:
                        for index in layout:
                            gp_index = mdf.append(Signal(t, t, name=f"s{index}"))
            
                            if index is None:
                                # set the channel as not priamry so it does not get saved
                                ch = mdf.groups[gp_index].channels[1]
                                mdf.groups[gp_index].channels._channels[1] = ch, False

                    path = mdf.save(Path(TestMDF.tempdir.name) / f"stack_{position}", overwrite=True)

                names = [f"s{index}" for index in layout if index is not None]
                expected = [
                    (f"s{index}", f"stacked from channel group {index}") for index in layout if index is not None
                ]
                for files_nr in (1, 2):
                    with self.subTest(version=version, position=position, files_nr=files_nr):
                        with MDF.stack([path] * files_nr) as stacked:
                            found = [
                                (channel.name, group.channel_group.comment.split(" of ")[0])
                                for group in stacked.groups
                                for channel in group.channels
                                if channel.name in names
                            ]
                        self.assertEqual(found, expected * files_nr)

    def test_resample_raster_0(self) -> None:
        sigs = [
            Signal(
                samples=np.ones(1000) * i,
                timestamps=np.arange(1000),
                name=f"Signal_{i}",
            )
            for i in range(20)
        ]

        mdf = MDF()
        mdf.append(sigs)
        mdf.configure(read_fragment_size=1)
        with self.assertRaises(MdfException):
            mdf = mdf.resample(raster=0)

        mdf.close()

    def test_resample(self) -> None:
        raster = 1.33
        sigs = [
            Signal(
                samples=np.arange(1000, dtype="f8"),
                timestamps=np.concatenate([np.arange(500), np.arange(1000, 1500)]),
                name=f"Signal_{i}",
            )
            for i in range(20)
        ]

        mdf = MDF()
        mdf.append(sigs)
        resampled = mdf.resample(raster=raster)
        mdf.close()

        target_timestamps = np.arange(0, 1500, 1.33)
        target_samples = np.concatenate(
            [
                np.arange(0, 500, 1.33),
                np.linspace(499.00215568862274, 499.9976646706587, 376),
                np.arange(500.1600000000001, 1000, 1.33),
            ]
        )

        for i, sig in enumerate(resampled.iter_channels(skip_master=True)):
            self.assertTrue(np.array_equal(sig.timestamps, target_timestamps))
            self.assertTrue(np.allclose(sig.samples, target_samples))

        resampled.close()

    def test_to_dataframe(self) -> None:
        dfs = [
            DataFrame(
                {
                    f"df_{i}_column_0": np.ones(5) * i,
                    f"df_{i}_column_1": np.arange(5) * i,
                }
            )
            for i in range(5)
        ]

        mdf = MDF()
        for df in dfs:
            mdf.append(df)

        target: dict[str, npt.NDArray[Any]] = {}
        for i in range(5):
            target[f"df_{i}_column_0"] = np.ones(5) * i
            target[f"df_{i}_column_1"] = np.arange(5) * i

        df = DataFrame(target)

        self.assertTrue(df.equals(mdf.to_dataframe()))
        mdf.close()

    def test_iter_to_dataframe(self) -> None:
        mdf = MDF()
        mdf.append(Signal(samples=np.arange(10, dtype="f8"), timestamps=np.arange(10, 20, dtype="f8"), name="Signal"))

        # the chunk size is estimated with 8 bytes per channel and master, so 64 bytes give 4 rows
        for time_as_date in (False, True):
            chunks = list(mdf.iter_to_dataframe(time_as_date=time_as_date, chunk_ram_size=64))
            self.assertEqual(len(chunks), 3)
            self.assertTrue(mdf.to_dataframe(time_as_date=time_as_date).equals(concat(chunks)))

        mdf.close()

    def test_to_dataframe_raster_channel_outside_selection(self) -> None:
        timestamps = np.arange(6, dtype="f8") * 0.5
        mdf = MDF()
        invalidation_bits = np.array([0, 1, 0, 0, 1, 0], dtype=bool)
        for name, delay in (("a", 0.0), ("b", 0.1), ("c", 0.2)):
            mdf.append(
                Signal(
                    samples=np.arange(6, dtype="f8"),
                    timestamps=timestamps + delay,
                    name=name,
                    invalidation_bits=invalidation_bits if name == "b" else None,
                )
            )

        expected = mdf.to_dataframe(raster="b")
        self.assertEqual(len(expected), 4)
        self.assertTrue(mdf.to_dataframe(channels=["a", "c"], raster="b").equals(expected[["a", "c"]]))

        expected_chunk = next(mdf.iter_to_dataframe(raster="b"))
        self.assertEqual(len(expected_chunk), 6)
        chunks = list(mdf.iter_to_dataframe(channels=["a", "c"], raster="b"))
        self.assertEqual(len(chunks), 1)
        self.assertTrue(chunks[0].equals(expected_chunk[["a", "c"]]))

        self.assertTrue(mdf.get_group(0, raster="b").equals(expected[["a"]]))

        # a channel name in two groups is looked up in the selection first
        mdf.append(Signal(samples=np.arange(6, dtype="f8"), timestamps=timestamps * 2 + 0.3, name="b"))
        df = mdf.get_group(1, raster="b")
        self.assertTrue(np.allclose(df.index, timestamps[~invalidation_bits]))

        mdf.close()

    def test_to_dataframe_index_without_inplace(self) -> None:
        mdf = MDF()
        mdf.append(Signal(samples=np.arange(10, dtype="f8"), timestamps=np.arange(10, 20, dtype="f8"), name="Signal"))

        # pandas 3.1 deprecates inplace=True (PDEP-8) and pandas 4 removes it
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="The inplace keyword")
            for time_as_date in (False, True):
                df = mdf.to_dataframe(time_as_date=time_as_date)
                chunks = list(mdf.iter_to_dataframe(time_as_date=time_as_date))
                self.assertTrue(df.equals(concat(chunks)))
                self.assertEqual(df.index.name, "timestamps")

        self.assertEqual(mdf.to_dataframe().index.tolist(), np.arange(10, dtype="f8").tolist())
        mdf.close()

    def test_to_dataframe_invalidation_with_duplicate_timestamps(self) -> None:
        cases = [
            (
                np.array([0.0, 1.0, 1.0, 2.0, 3.0]),
                np.array([False, True, False, False, False]),
                [10.0, 30.0, 40.0, 50.0],
            ),
            (
                np.array([0.0, 1.0, 1.0, 2.0, 3.0]),
                np.array([False, False, False, False, True]),
                [10.0, 20.0, 40.0, np.nan],
            ),
            (
                np.array([0.0, 1.0, 2.0, 3.0, 3.0]),
                np.array([False, True, False, False, False]),
                [10.0, np.nan, 30.0, 40.0],
            ),
        ]
        samples = np.array([10.0, 20.0, 30.0, 40.0, 50.0])

        for idx, (ts, inv, exp_vals) in enumerate(cases):
            with self.subTest(case=idx):
                with MDF() as mdf:
                    mdf.append(Signal(samples=samples, timestamps=ts, name="sig", invalidation_bits=inv))
                    df = mdf.to_dataframe(use_interpolation=False)
                    iter_df = concat(list(mdf.iter_to_dataframe(use_interpolation=False)))
                self.assertEqual(df.index.tolist(), [0.0, 1.0, 2.0, 3.0])
                np.testing.assert_allclose(df["sig"].to_numpy(), exp_vals, equal_nan=True)
                dedup_iter = iter_df[~iter_df.index.duplicated(keep="first")]
                np.testing.assert_allclose(dedup_iter["sig"].to_numpy(), exp_vals, equal_nan=True)

    def test_search(self) -> None:
        sigs = [
            Signal(
                samples=np.ones(1),
                timestamps=np.arange(1),
                name=ch_name,
            )
            for ch_name in ["foo", "Bar", "baz"]
        ]
        mdf = MDF()
        mdf.append(sigs)

        # plain text matching
        self.assertEqual(["foo"], mdf.search(pattern="foo"), msg="name match full")
        self.assertEqual(["foo"], mdf.search(pattern="oo", mode="plain"), msg="name match part")
        self.assertEqual(
            [],
            mdf.search(pattern="FOO", mode=SearchMode.plain, case_insensitive=False),
            msg="name match case-sensitive (no match)",
        )
        self.assertEqual(
            ["foo"],
            mdf.search(pattern="FOO", mode=SearchMode.plain, case_insensitive=True),
            msg="name match case-insensitive (match)",
        )

        # regex matching
        self.assertEqual(["Bar"], mdf.search(pattern="^Bar$", mode="regex"), msg="regex match full")
        self.assertEqual(
            ["baz"],
            mdf.search(pattern="z$", mode=SearchMode.regex),
            msg="regex match part",
        )
        self.assertEqual(
            ["baz"],
            mdf.search(pattern="b.*", mode=SearchMode.regex, case_insensitive=False),
            msg="regex match case-sensitive",
        )
        self.assertEqual(
            ["Bar", "baz"],
            mdf.search(pattern="b.*", mode=SearchMode.regex, case_insensitive=True),
            msg="regex match case-insensitive",
        )

        # wildcard matching
        self.assertEqual(
            ["Bar"],
            mdf.search(pattern="Bar", mode="wildcard"),
            msg="wildcard match full",
        )
        self.assertEqual(
            ["foo"],
            mdf.search(pattern="*oo", mode=SearchMode.wildcard),
            msg="wildcard match part",
        )
        self.assertEqual(
            ["baz"],
            mdf.search(pattern="b*", mode=SearchMode.wildcard, case_insensitive=False),
            msg="wildcard match case-sensitive",
        )
        self.assertEqual(
            ["Bar", "baz"],
            mdf.search(pattern="b*", mode=SearchMode.wildcard, case_insensitive=True),
            msg="wildcard match case-insensitive",
        )


if __name__ == "__main__":
    unittest.main()
