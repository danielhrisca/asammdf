"""asammdf utility functions and classes"""

import ast
from collections.abc import Buffer, Callable, Iterator
from functools import lru_cache, wraps
import importlib
import logging
import mmap
import multiprocessing
import os
from pathlib import Path
from random import randint
import re
import string
from struct import Struct
import subprocess
import sys
from tempfile import gettempdir, NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from types import TracebackType
import typing
from typing import Any, Final, Literal, LiteralString, Optional, overload, Protocol, Union, Unpack
import xml.etree.ElementTree as ET

from canmatrix.canmatrix import CanMatrix, matrix_class
import canmatrix.formats
from chardet import detect
import numpy as np
from numpy import arange, bool_, interp, where
from numpy.typing import NDArray
import pandas as pd
from pandas import Series
from typing_extensions import (
    ParamSpec,
    runtime_checkable,
    TypedDict,
    TypeIs,
    TypeVar,
)

from . import v2_v3_constants as v3c
from . import v4_constants as v4c
from .blocks_common import UnpackFrom
from .options import GLOBAL_OPTIONS
from .types import StrPath
from .cutils import strip_text

NOT_FOUND = 0xFFFFFFFF
CHANNEL_GROUP = 0xFFFFFFFFFFFFFFFF


class Terminated(Exception):
    def __init__(self, *args: object) -> None:
        super().__init__("terminated by user", *args)


THREAD_COUNT: Final = max(multiprocessing.cpu_count() - 1, 1)
target_byte_order: Final = "<=|" if sys.byteorder == "little" else ">=|"


UINT8_u: Callable[[Buffer], tuple[int]] = Struct("<B").unpack
UINT16_u: Callable[[Buffer], tuple[int]] = Struct("<H").unpack
UINT32_p = Struct("<I").pack
UINT32_u: Callable[[Buffer], tuple[int]] = Struct("<I").unpack
UINT64_u: Callable[[Buffer], tuple[int]] = Struct("<Q").unpack
UINT8_uf: UnpackFrom[tuple[int]] = Struct("<B").unpack_from
UINT16_uf: UnpackFrom[tuple[int]] = Struct("<H").unpack_from
UINT32_uf: UnpackFrom[tuple[int]] = Struct("<I").unpack_from
UINT64_uf: UnpackFrom[tuple[int]] = Struct("<Q").unpack_from
FLOAT64_u: Callable[[Buffer], tuple[float]] = Struct("<d").unpack
FLOAT64_uf: UnpackFrom[tuple[float]] = Struct("<d").unpack_from
TWO_UINT64_u: Callable[[Buffer], tuple[int, int]] = Struct("<2Q").unpack
TWO_UINT64_uf: UnpackFrom[tuple[int, int]] = Struct("<2Q").unpack_from
BLK_COMMON_uf: UnpackFrom[tuple[bytes, int]] = Struct("<4s4xQ").unpack_from
BLK_COMMON_u: Callable[[Buffer], tuple[bytes, int]] = Struct("<4s4xQ8x").unpack

EMPTY_TUPLE: Final = ()

_xmlns_pattern = re.compile(' xmlns="[^"]*"')

logger = logging.getLogger("asammdf")

__all__ = [
    "CHANNEL_COUNT",
    "CONVERT",
    "MDF2_VERSIONS",
    "MDF3_VERSIONS",
    "MDF4_VERSIONS",
    "MERGE",
    "SUPPORTED_VERSIONS",
    "ChannelsDB",
    "MdfException",
    "UniqueDB",
    "extract_xml_comment",
    "fmt_to_datatype_v3",
    "fmt_to_datatype_v4",
    "get_fmt_v3",
    "get_fmt_v4",
    "get_text_v4",
    "matlab_compatible",
    "validate_version_argument",
]

_channel_count = (1000, 2000, 10000, 20000)
CHANNEL_COUNT: Final = arange(0, 20000, 1000, dtype=np.dtype("<u4"))

_convert = (10 * 2**20, 20 * 2**20, 30 * 2**20, 40 * 2**20)
CONVERT: Final = interp(CHANNEL_COUNT, _channel_count, _convert).astype("<u4")

_merge = (10 * 2**20, 20 * 2**20, 35 * 2**20, 60 * 2**20)
MERGE: Final = interp(CHANNEL_COUNT, _channel_count, _merge).astype("<u4")

MDF2_VERSIONS: Final[tuple[LiteralString, ...]] = ("2.00", "2.10", "2.14")
MDF3_VERSIONS: Final[tuple[LiteralString, ...]] = ("3.00", "3.10", "3.20", "3.30")
MDF4_VERSIONS: Final[tuple[LiteralString, ...]] = ("4.00", "4.10", "4.11", "4.20", "4.30")
SUPPORTED_VERSIONS: Final = MDF2_VERSIONS + MDF3_VERSIONS + MDF4_VERSIONS

ALLOWED_MATLAB_CHARS: Final = set(string.ascii_letters + string.digits + "_")


class MdfException(Exception):
    """MDF Exception class."""

    def __repr__(self) -> str:
        return f"asammdf MdfException: {self.args[0]}"


def extract_xml_comment(comment: str) -> str:
    """Extract *TX* tag or otherwise the *common_properties* from an XML comment.

    Parameters
    ----------
    comment : str
        XML string comment.

    Returns
    -------
    comment : str
        Extracted string.
    """

    comment = comment.replace(' xmlns="http://www.asam.net/mdf/v4"', "")
    try:
        comment_elem = ET.fromstring(comment)
        match = comment_elem.find(".//TX")
        if match is None:
            common_properties = comment_elem.find(".//common_properties")
            if common_properties is not None:
                comments: list[str] = []
                for e in common_properties:
                    field = f"{e.get('name')}: {e.text}"
                    comments.append(field)
                comment = "\n".join(comments)
            else:
                comment = ""
        else:
            comment = match.text or ""
    except ET.ParseError:
        pass

    return comment


def matlab_compatible(name: str) -> str:
    """Make a channel name compatible with Matlab variable naming.

    Parameters
    ----------
    name : str
        Channel name.

    Returns
    -------
    compatible_name : str
        Channel name compatible with Matlab.
    """

    compatible_names = [ch if ch in ALLOWED_MATLAB_CHARS else "_" for ch in name]
    compatible_name = "".join(compatible_names)

    if compatible_name[0] not in string.ascii_letters:
        compatible_name = "M_" + compatible_name

    # max variable name is 63 and 3 chars are reserved
    # for get_unique_name in case of multiple channel name occurrence
    return compatible_name[:60]


@runtime_checkable
class FileLike(Protocol):
    def __iter__(self) -> Iterator[bytes]: ...
    def close(self) -> None: ...
    def read(self, size: int | None = -1, /) -> bytes: ...
    def seek(self, target: int, whence: int = 0, /) -> int: ...
    def tell(self) -> int: ...
    def write(self, buffer: Buffer, /) -> int: ...


class BlockKwargs(TypedDict, total=False):
    stream: FileLike | mmap.mmap
    mapped: bool
    address: int


@overload
def get_text_v3(
    address: int,
    stream: FileLike | mmap.mmap,
    mapped: bool = ...,
    decode: Literal[True] = ...,
) -> str: ...


@overload
def get_text_v3(
    address: int,
    stream: FileLike | mmap.mmap,
    mapped: bool = ...,
    *,
    decode: Literal[False],
) -> bytes: ...


@overload
def get_text_v3(address: int, stream: FileLike | mmap.mmap, mapped: bool = ..., decode: bool = ...) -> bytes | str: ...


def get_text_v3(address: int, stream: FileLike | mmap.mmap, mapped: bool = False, decode: bool = True) -> bytes | str:
    """Faster way to extract strings from MDF versions 2 and 3 TextBlock.

    Parameters
    ----------
    address : int
        TextBlock address.
    stream : handle
        File IO handle.
    mapped : bool, default False
        Flag for mapped stream.
    decode : bool, default True
        Option to auto-detect character encoding and return decoded str instead
        of raw bytes.

    Returns
    -------
    text : str | bytes
        Unicode string or bytes object depending on the `decode` argument.
    """

    if address == 0:
        return "" if decode else b""

    if mapped:
        block_id = stream[address : address + 2]
        if block_id != b"TX":
            return "" if decode else b""
        (size,) = UINT16_uf(stream, address + 2)
        text_bytes = strip_text(stream[address + 4 : address + size])
    else:
        stream.seek(address)
        block_id = stream.read(2)
        if block_id != b"TX":
            return "" if decode else b""
        size = UINT16_u(stream.read(2))[0] - 4
        text_bytes = strip_text(stream.read(size))

    text: bytes | str

    if decode:
        try:
            text = text_bytes.decode("latin-1")
        except UnicodeDecodeError:
            encoding = detect(text_bytes)["encoding"]
            if encoding:
                try:
                    text = text_bytes.decode(encoding, "ignore")
                except:
                    text = "<!text_decode_error>"
            else:
                text = "<!text_decode_error>"
    else:
        text = text_bytes

    return text


@overload
def get_text_v4(
    address: int,
    stream: FileLike | mmap.mmap,
    mapped: bool = ...,
    decode: Literal[True] = ...,
    *,
    file_limit: int | float = float("inf"),
) -> str: ...


@overload
def get_text_v4(
    address: int,
    stream: FileLike | mmap.mmap,
    mapped: bool = ...,
    *,
    decode: Literal[False],
    file_limit: int | float = float("inf"),
) -> bytes: ...


@overload
def get_text_v4(
    address: int,
    stream: FileLike | mmap.mmap,
    mapped: bool = ...,
    decode: bool = ...,
    *,
    file_limit: int | float = float("inf"),
) -> bytes | str: ...


def get_text_v4(
    address: int,
    stream: FileLike | mmap.mmap,
    mapped: bool = False,
    decode: bool = True,
    *,
    file_limit: int | float = float("inf"),
) -> bytes | str:
    """Faster way to extract strings from MDF version 4 TextBlock.

    Parameters
    ----------
    address : int
        TextBlock address.
    stream : handle
        File IO handle.
    mapped : bool, default False
        Flag for mapped stream.
    decode : bool, default True
        Option to auto-detect character encoding and return decoded str instead
        of raw bytes.

    Returns
    -------
    text : str | bytes
        Unicode string or bytes object depending on the `decode` argument.
    """

    if address == 0:
        return "" if decode else b""

    if mapped:
        if address + 16 > file_limit:
            handle_incomplete_block(address, file_limit)
            return "" if decode else b""

        block_id, size = BLK_COMMON_uf(stream, address)
        if block_id not in (b"##TX", b"##MD"):
            return "" if decode else b""

        if (end_of_string := address + size) > file_limit:
            handle_incomplete_block(address, file_limit)
            return "" if decode else b""

        text_bytes = strip_text(stream[address + 24 : end_of_string])

    else:
        if address + 24 > file_limit:
            handle_incomplete_block(address, file_limit)
            return "" if decode else b""
        stream.seek(address)
        block_id, size = BLK_COMMON_u(stream.read(24))
        if block_id not in (b"##TX", b"##MD"):
            return "" if decode else b""

        if address + size > file_limit:
            handle_incomplete_block(address, file_limit)
            return "" if decode else b""

        text_bytes = strip_text(stream.read(size - 24))

    if not decode:
        return text_bytes

    try:
        decoded_text = text_bytes.decode("utf-8")
    except UnicodeDecodeError:
        encoding = detect(text_bytes)["encoding"]
        if encoding:
            try:
                decoded_text = text_bytes.decode(encoding, "ignore")
            except:
                decoded_text = "<!text_decode_error>"
        else:
            decoded_text = "<!text_decode_error>"

    return decoded_text


def sanitize_xml(text: str) -> str:
    return re.sub(_xmlns_pattern, "", text)


def extract_display_names(comment: str) -> dict[str, str]:
    comment = comment.replace(' xmlns="http://www.asam.net/mdf/v4"', "")
    display_names = {}
    if comment.startswith("<CN") and "<names>" in comment:
        try:
            start = comment.index("<names>")
            end = comment.index("</names>") + 8
            names = ET.fromstring(comment[start:end])
            for i, elem in enumerate(names.iter()):
                if i == 0:
                    continue
                if elem.text is None:
                    raise ValueError("text is None")
                display_names[elem.text.strip(" \t\r\n\v\0")] = elem.tag

        except:
            pass

    return display_names


class EncryptionInfo(TypedDict, total=False):
    encrypted: bool
    algorithm: str
    original_md5_sum: str
    original_size: int


def extract_encryption_information(comment: str) -> EncryptionInfo:
    info: EncryptionInfo = {}
    comment = comment.replace(' xmlns="http://www.asam.net/mdf/v4"', "")
    if comment.startswith("<ATcomment") and "<encrypted>" in comment:
        try:
            comment_elem = ET.fromstring(comment)
            for match in comment_elem.findall(".//extensions/extension"):
                elem = match.find("encrypted")
                if elem is None:
                    raise RuntimeError("cannot find 'encrypted' Element")
                if elem.text is None:
                    raise RuntimeError("text is None")
                encrypted = elem.text.strip().lower() == "true"
                elem = match.find("algorithm")
                if elem is None:
                    raise RuntimeError("cannot find 'algorithm' Element")
                if elem.text is None:
                    raise RuntimeError("text is None")
                algorithm = elem.text.strip().lower()
                elem = match.find("original_md5_sum")
                if elem is None:
                    raise RuntimeError("cannot find 'original_md5_sum' Element")
                if elem.text is None:
                    raise RuntimeError("text is None")
                original_md5_sum = elem.text.strip().lower()
                elem = match.find("original_size")
                if elem is None:
                    raise RuntimeError("cannot find 'original_size' Element")
                if elem.text is None:
                    raise RuntimeError("text is None")
                original_size = int(elem.text)

                info["encrypted"] = encrypted
                info["algorithm"] = algorithm
                info["original_md5_sum"] = original_md5_sum
                info["original_size"] = original_size
                break
        except:
            pass

    return info


def extract_ev_tool(comment: str) -> str:
    tool = ""
    comment = comment.replace(' xmlns="http://www.asam.net/mdf/v4"', "")
    try:
        comment_elem = ET.fromstring(comment)
        match = comment_elem.find(".//tool")
        if match is None:
            tool = ""
        else:
            tool = match.text or ""
    except:
        pass

    return tool


@lru_cache(maxsize=1024)
def get_fmt_v3(data_type: int, size: int, byte_order: int = v3c.BYTE_ORDER_INTEL) -> str:
    """Convert MDF versions 2 and 3 channel data type to numpy dtype format
    string.

    Parameters
    ----------
    data_type : int
        MDF channel data type.
    size : int
        Data bit size.
    byte_order : int, default 0 (BYTE_ORDER_INTEL)
        Integer code for byte order (endianness).

    Returns
    -------
    fmt : str
        Numpy compatible data type format string.
    """
    if data_type in (v3c.DATA_TYPE_STRING, v3c.DATA_TYPE_BYTEARRAY):
        size = size // 8
        if data_type == v3c.DATA_TYPE_STRING:
            fmt = f"S{size}"
        else:
            fmt = f"({size},)u1"
    else:
        if size > 64 and data_type in (
            v3c.DATA_TYPE_UNSIGNED_INTEL,
            v3c.DATA_TYPE_UNSIGNED,
            v3c.DATA_TYPE_UNSIGNED_MOTOROLA,
            v3c.DATA_TYPE_SIGNED_INTEL,
            v3c.DATA_TYPE_SIGNED,
            v3c.DATA_TYPE_SIGNED_MOTOROLA,
        ):
            fmt = f"({size // 8},)u1"
        else:
            if size <= 8:
                size = 1
            elif size <= 16:
                size = 2
            elif size <= 32:
                size = 4
            elif size <= 64:
                size = 8
            else:
                size = size // 8

            match data_type:
                case v3c.DATA_TYPE_UNSIGNED_INTEL:
                    fmt = f"<u{size}"

                case v3c.DATA_TYPE_UNSIGNED:
                    if byte_order == v3c.BYTE_ORDER_INTEL:
                        fmt = f"<u{size}"
                    else:
                        fmt = f">u{size}"

                case v3c.DATA_TYPE_UNSIGNED_MOTOROLA:
                    fmt = f">u{size}"

                case v3c.DATA_TYPE_SIGNED_INTEL:
                    fmt = f"<i{size}"

                case v3c.DATA_TYPE_SIGNED:
                    if byte_order == v3c.BYTE_ORDER_INTEL:
                        fmt = f"<i{size}"
                    else:
                        fmt = f">i{size}"

                case v3c.DATA_TYPE_SIGNED_MOTOROLA:
                    fmt = f">i{size}"

                case v3c.DATA_TYPE_FLOAT_INTEL | v3c.DATA_TYPE_DOUBLE_INTEL:
                    fmt = f"<f{size}"

                case v3c.DATA_TYPE_FLOAT_MOTOROLA | v3c.DATA_TYPE_DOUBLE_MOTOROLA:
                    fmt = f">f{size}"

                case v3c.DATA_TYPE_FLOAT | v3c.DATA_TYPE_DOUBLE:
                    if byte_order == v3c.BYTE_ORDER_INTEL:
                        fmt = f"<f{size}"
                    else:
                        fmt = f">f{size}"

    return fmt


@lru_cache(maxsize=1024)
def get_fmt_v4(data_type: int, size: int, channel_type: int = v4c.CHANNEL_TYPE_VALUE) -> str:
    """Convert MDF version 4 channel data type to numpy dtype format string.

    Parameters
    ----------
    data_type : int
        MDF channel data type.
    size : int
        Data bit size.
    channel_type : int, default 0 (CHANNEL_TYPE_VALUE)
        MDF channel type.

    Returns
    -------
    fmt : str
        Numpy compatible data type format string.
    """
    if data_type in v4c.NON_SCALAR_TYPES:
        size = size // 8 or 1

        if data_type in (
            v4c.DATA_TYPE_BYTEARRAY,
            v4c.DATA_TYPE_MIME_STREAM,
            v4c.DATA_TYPE_MIME_SAMPLE,
        ):
            if channel_type == v4c.CHANNEL_TYPE_VLSD:
                fmt = f"<u{size}"
            else:
                fmt = f"({size},)u1"

        elif data_type in v4c.STRING_TYPES:
            if channel_type == v4c.CHANNEL_TYPE_VALUE:
                fmt = f"S{size}"
            else:
                fmt = f"<u{size}"

        elif data_type == v4c.DATA_TYPE_CANOPEN_DATE:
            fmt = "V7"

        elif data_type == v4c.DATA_TYPE_CANOPEN_TIME:
            fmt = "V6"

    elif channel_type in v4c.VIRTUAL_TYPES:
        match data_type:
            case v4c.DATA_TYPE_UNSIGNED_INTEL:
                fmt = "<u8"

            case v4c.DATA_TYPE_UNSIGNED_MOTOROLA:
                fmt = ">u8"

            case v4c.DATA_TYPE_SIGNED_INTEL:
                fmt = "<i8"

            case v4c.DATA_TYPE_SIGNED_MOTOROLA:
                fmt = ">i8"

            case v4c.DATA_TYPE_REAL_INTEL:
                fmt = "<f8"

            case v4c.DATA_TYPE_REAL_MOTOROLA:
                fmt = ">f8"
            case v4c.DATA_TYPE_COMPLEX_INTEL:
                fmt = "<c8"
            case v4c.DATA_TYPE_COMPLEX_MOTOROLA:
                fmt = ">c8"

    else:
        if size > 64 and data_type in (
            v4c.DATA_TYPE_UNSIGNED_INTEL,
            v4c.DATA_TYPE_UNSIGNED_MOTOROLA,
            v4c.DATA_TYPE_SIGNED_INTEL,
            v4c.DATA_TYPE_SIGNED_MOTOROLA,
        ):
            fmt = f"({size // 8},)u1"
        elif size > 128 and data_type in (v4c.DATA_TYPE_REAL_INTEL, v4c.DATA_TYPE_REAL_MOTOROLA):
            # wider than any numpy float type, read as raw bytes
            fmt = f"({size // 8},)u1"
        else:
            if size <= 8:
                size = 1
            elif size <= 16:
                size = 2
            elif size <= 32:
                size = 4
            elif size <= 64:
                size = 8
            else:
                size = size // 8

            match data_type:
                case v4c.DATA_TYPE_UNSIGNED_INTEL:
                    fmt = f"<u{size}"

                case v4c.DATA_TYPE_UNSIGNED_MOTOROLA:
                    fmt = f">u{size}"

                case v4c.DATA_TYPE_SIGNED_INTEL:
                    fmt = f"<i{size}"

                case v4c.DATA_TYPE_SIGNED_MOTOROLA:
                    fmt = f">i{size}"

                case v4c.DATA_TYPE_REAL_INTEL:
                    fmt = f"<f{size}"

                case v4c.DATA_TYPE_REAL_MOTOROLA:
                    fmt = f">f{size}"
                case v4c.DATA_TYPE_COMPLEX_INTEL:
                    fmt = f"<c{size}"
                case v4c.DATA_TYPE_COMPLEX_MOTOROLA:
                    fmt = f">c{size}"

    return fmt


@lru_cache(maxsize=1024)
def fmt_to_datatype_v3(fmt: np.dtype[Any], shape: tuple[int, ...], array: bool = False) -> tuple[int, int]:
    """Convert numpy dtype format string to MDF versions 2 and 3
    channel data type and size.

    Parameters
    ----------
    fmt : numpy.dtype
        Numpy data type.
    shape : tuple
        Numpy array shape.
    array : bool, default False
        Disambiguate between bytearray and channel array.

    Returns
    -------
    data_type, size : int, int
        Integer data type as defined by ASAM MDF and bit size.
    """
    byteorder = fmt.byteorder
    if byteorder in "=|":
        byteorder = "<" if sys.byteorder == "little" else ">"
    size = fmt.itemsize * 8
    kind = fmt.kind

    if not array and shape[1:] and fmt.itemsize == 1 and kind == "u":
        data_type = v3c.DATA_TYPE_BYTEARRAY
        for dim in shape[1:]:
            size *= dim
    else:
        match kind:
            case "u":
                if byteorder == "<":
                    data_type = v3c.DATA_TYPE_UNSIGNED_INTEL
                else:
                    data_type = v3c.DATA_TYPE_UNSIGNED_MOTOROLA
            case "i":
                if byteorder == "<":
                    data_type = v3c.DATA_TYPE_SIGNED_INTEL
                else:
                    data_type = v3c.DATA_TYPE_SIGNED_MOTOROLA
            case "f":
                if byteorder == "<":
                    if size == 32:
                        data_type = v3c.DATA_TYPE_FLOAT
                    else:
                        data_type = v3c.DATA_TYPE_DOUBLE
                else:
                    if size == 32:
                        data_type = v3c.DATA_TYPE_FLOAT_MOTOROLA
                    else:
                        data_type = v3c.DATA_TYPE_DOUBLE_MOTOROLA
            case "S" | "V":
                data_type = v3c.DATA_TYPE_STRING
            case "b":
                data_type = v3c.DATA_TYPE_UNSIGNED_INTEL
                size = 1
            case _:
                message = f"Unknown type: dtype={fmt}, shape={shape}"
                logger.exception(message)
                raise MdfException(message)

    return data_type, size


@lru_cache(maxsize=1024)
def info_to_datatype_v4(signed: bool, little_endian: bool) -> int:
    """Map CAN signal to MDF integer types.

    Parameters
    ----------
    signed : bool
        Signal is flagged as signed in the CAN database.
    little_endian : bool
        Signal is flagged as little-endian (Intel) in the CAN database.

    Returns
    -------
    datatype : int
        Integer code for MDF channel data type.
    """

    if signed:
        if little_endian:
            datatype = v4c.DATA_TYPE_SIGNED_INTEL
        else:
            datatype = v4c.DATA_TYPE_SIGNED_MOTOROLA
    else:
        if little_endian:
            datatype = v4c.DATA_TYPE_UNSIGNED_INTEL
        else:
            datatype = v4c.DATA_TYPE_UNSIGNED_MOTOROLA

    return datatype


@lru_cache(maxsize=1024)
def fmt_to_datatype_v4(fmt: np.dtype[Any], shape: tuple[int, ...], array: bool = False) -> tuple[int, int]:
    """Convert numpy dtype format string to MDF version 4 channel data
    type and size.

    Parameters
    ----------
    fmt : numpy.dtype
        Numpy data type.
    shape : tuple
        Numpy array shape.
    array : bool, default False
        Disambiguate between bytearray and channel array.

    Returns
    -------
    data_type, size : int, int
        Integer data type as defined by ASAM MDF and bit size.
    """
    byteorder = fmt.byteorder
    if byteorder in "=|":
        byteorder = "<" if sys.byteorder == "little" else ">"
    size = fmt.itemsize * 8
    kind = fmt.kind

    if array and kind == 'V':
        # array of structs
        data_type =  v4c.DATA_TYPE_BYTEARRAY

    elif not array and len(shape) > 1 and size == 8 and kind == "u":
        data_type = v4c.DATA_TYPE_BYTEARRAY
        for dim in shape[1:]:
            size *= dim
    else:
        match kind:
            case "u":
                if byteorder == "<":
                    data_type = v4c.DATA_TYPE_UNSIGNED_INTEL
                else:
                    data_type = v4c.DATA_TYPE_UNSIGNED_MOTOROLA
            case "i":
                if byteorder == "<":
                    data_type = v4c.DATA_TYPE_SIGNED_INTEL
                else:
                    data_type = v4c.DATA_TYPE_SIGNED_MOTOROLA
            case "f":
                if byteorder == "<":
                    data_type = v4c.DATA_TYPE_REAL_INTEL
                else:
                    data_type = v4c.DATA_TYPE_REAL_MOTOROLA
            case "S":
                data_type = v4c.DATA_TYPE_STRING_LATIN_1
            case "V":
                if size == 6:
                    data_type = v4c.DATA_TYPE_CANOPEN_TIME
                elif size == 7:
                    data_type = v4c.DATA_TYPE_CANOPEN_DATE
                else:
                    data_type = v4c.DATA_TYPE_BYTEARRAY
            case "b":
                data_type = v4c.DATA_TYPE_UNSIGNED_INTEL
                size = 1
            case "c":
                if byteorder == "<":
                    data_type = v4c.DATA_TYPE_COMPLEX_INTEL
                else:
                    data_type = v4c.DATA_TYPE_COMPLEX_MOTOROLA
            case _:
                message = f"Unknown type: dtype={fmt}, shape={shape}"
                logger.exception(message)
                raise MdfException(message)

    return data_type, size


def as_non_byte_sized_signed_int(integer_array: NDArray[Any], bit_length: int) -> NDArray[Any]:
    """The MDF spec allows values to be encoded as integers that aren't
    byte-sized. Numpy only knows how to do two's complement on byte-sized
    integers (i.e. int16, int32, int64, etc.), so we have to calculate two's
    complement ourselves in order to handle signed integers with unconventional
    lengths.

    Parameters
    ----------
    integer_array : np.ndarray
        Array of integers to apply two's complement to.
    bit_length : int
        Number of bits to sample from the array.

    Returns
    -------
    integer_array : np.ndarray
        Signed integer array with non-byte-sized two's complement applied.
    """

    if integer_array.flags.writeable:
        integer_array &= (1 << bit_length) - 1  # Zero out the unwanted bits
        truncated_integers = integer_array
    else:
        truncated_integers = integer_array & ((1 << bit_length) - 1)  # Zero out the unwanted bits
    if truncated_integers.dtype.itemsize == 8 and 0 < bit_length < 64:
        # Multiplying a uint64 array by np.int8(-1) promotes the result to float64,
        # which loses the low bits of values beyond 2**53. Sign-extend into int64
        # with an arithmetic shift instead.
        shift = 64 - bit_length
        return (truncated_integers.astype("<i8") << shift) >> shift

    return where(
        truncated_integers >> bit_length - 1,  # sign bit as a truth series (True when negative)
        (2**bit_length - truncated_integers) * np.int8(-1),  # when negative, do two's complement
        truncated_integers,  # when positive, return the truncated int
    )


def count_channel_groups(
    stream: FileLike | mmap.mmap, include_channels: bool = False, mapped: bool = False
) -> tuple[int, int]:
    """Count all channel groups as fast as possible. This is used to provide
    reliable progress information when loading a file using the GUI.

    Parameters
    ----------
    stream : file handle
        Opened file handle.
    include_channels : bool, default False
        Also count channels.
    mapped : bool, default False
        Flag for mapped stream.

    Returns
    -------
    count : int
        Channel group count.
    """

    count = 0
    ch_count = 0

    stream.seek(0, 2)
    file_limit = stream.tell()

    stream.seek(64)
    blk_id = stream.read(2)
    if blk_id == b"HD":
        version = 3
    else:
        blk_id += stream.read(2)
        if blk_id == b"##HD":
            version = 4
        else:
            raise MdfException(f"'{getattr(stream, 'name', stream)}' is not a valid MDF file")

    if version >= 4:
        if mapped:
            dg_addr = UINT64_uf(stream, 88)[0]
            while dg_addr:
                stream.seek(dg_addr + 32)
                cg_addr = UINT64_uf(stream, dg_addr + 32)[0]
                while cg_addr:
                    count += 1
                    if include_channels:
                        ch_addr = UINT64_uf(stream, cg_addr + 32)[0]
                        while ch_addr:
                            ch_count += 1
                            ch_addr = UINT64_uf(stream, ch_addr + 24)[0]
                            if ch_addr >= file_limit:
                                raise MdfException("File is a corrupted MDF file - Invalid CH block address")

                    cg_addr = UINT64_uf(stream, cg_addr + 24)[0]
                    if cg_addr >= file_limit:
                        raise MdfException("File is a corrupted MDF file - Invalid CG block address")

                dg_addr = UINT64_uf(stream, dg_addr + 24)[0]
                if dg_addr >= file_limit:
                    raise MdfException("File is a corrupted MDF file - Invalid DG block address")
        else:
            stream.seek(88, 0)
            dg_addr = UINT64_u(stream.read(8))[0]
            while dg_addr:
                stream.seek(dg_addr + 32)
                cg_addr = UINT64_u(stream.read(8))[0]
                while cg_addr:
                    count += 1
                    if include_channels:
                        stream.seek(cg_addr + 32)
                        ch_addr = UINT64_u(stream.read(8))[0]
                        while ch_addr:
                            ch_count += 1
                            stream.seek(ch_addr + 24)
                            ch_addr = UINT64_u(stream.read(8))[0]
                            if ch_addr >= file_limit:
                                raise MdfException("File is a corrupted MDF file - Invalid CH block address")

                    stream.seek(cg_addr + 24)
                    cg_addr = UINT64_u(stream.read(8))[0]
                    if cg_addr >= file_limit:
                        raise MdfException("File is a corrupted MDF file - Invalid CG block address")

                stream.seek(dg_addr + 24)
                dg_addr = UINT64_u(stream.read(8))[0]

                if dg_addr >= file_limit:
                    raise MdfException("File is a corrupted MDF file - Invalid DG block address")

    else:
        stream.seek(68, 0)
        dg_addr = UINT32_u(stream.read(4))[0]
        while dg_addr:
            stream.seek(dg_addr + 8)
            cg_addr = UINT32_u(stream.read(4))[0]
            while cg_addr:
                count += 1
                if include_channels:
                    stream.seek(cg_addr + 8)
                    ch_addr = UINT32_u(stream.read(4))[0]
                    while ch_addr:
                        ch_count += 1
                        stream.seek(ch_addr + 4)
                        ch_addr = UINT32_u(stream.read(4))[0]
                        if ch_addr >= file_limit:
                            raise MdfException("File is a corrupted MDF file - Invalid CH block address")

                stream.seek(cg_addr + 4)
                cg_addr = UINT32_u(stream.read(4))[0]
                if cg_addr >= file_limit:
                    raise MdfException("File is a corrupted MDF file - Invalid CG block address")

            stream.seek(dg_addr + 4)
            dg_addr = UINT32_u(stream.read(4))[0]

            if dg_addr >= file_limit:
                raise MdfException("File is a corrupted MDF file - Invalid DG block address")

    return count, ch_count


@overload
def validate_version_argument(version: v3c.Version2, hint: Literal[2]) -> v3c.Version2: ...


@overload
def validate_version_argument(version: v3c.Version2 | v3c.Version, hint: Literal[3]) -> v3c.Version2 | v3c.Version: ...


@overload
def validate_version_argument(version: v4c.Version, hint: Literal[4] = ...) -> v4c.Version: ...


@overload
def validate_version_argument(version: str, hint: int = ...) -> v3c.Version2 | v3c.Version | v4c.Version: ...


def validate_version_argument(version: str, hint: int = 4) -> v3c.Version2 | v3c.Version | v4c.Version:
    """Validate the version argument against the supported MDF versions. The
    default version used depends on the hint MDF major revision.

    Parameters
    ----------
    version : str
        Requested MDF version.
    hint : int, default 4
        MDF revision hint.

    Returns
    -------
    valid_version : str
        Valid version.
    """
    valid_version: v3c.Version2 | v3c.Version | v4c.Version
    if version not in SUPPORTED_VERSIONS:
        if hint == 2:
            valid_version = "2.14"
        elif hint == 3:
            valid_version = "3.30"
        else:
            valid_version = "4.10"
        message = 'Unknown MDF version "{}". The available versions are {}; automatically using version "{}"'
        message = message.format(version, SUPPORTED_VERSIONS, valid_version)
        logger.warning(message)
    else:
        valid_version = typing.cast(v3c.Version2 | v3c.Version | v4c.Version, version)
    return valid_version


class ChannelsDB(dict[str, list[tuple[int, int]]]):
    def __init__(self) -> None:
        super().__init__()

    def add(self, channel_name: str, entry: tuple[int, int]) -> None:
        """Add name to channels database and check if it contains a source
        path.

        Parameters
        ----------
        channel_name : str
            Name that needs to be added to the database.
        entry : tuple
            (group index, channel index) pair.
        """
        if channel_name:
            if channel_name not in self:
                self[channel_name] = [entry,]
            # all names of a channel are added one after the other
            elif self[channel_name][-1] != entry:
                self[channel_name].append(entry)


class ChannelsStore:

    def __init__(self, group: int = 0):
        self._channels = {}
        self.index : int = 0
        self._group : int = group
        self._last = None

    def add(self, channel, primary: bool = True, component=False) -> tuple[int, int]:
        index = self.index
        group = self.group

        self._channels[index] = channel, primary
        channel.index = index
        channel.group = group
        if primary:
            self._last = channel
        self.index += 1

        return group, index

    def all(self):
        for channel, primary in self._channels.values():
            yield channel 

    def all_channels(self):
        return list(self._channels)

    def clear(self):
        self._channels.clear()
        self._last = None
        self.index = 0

    def contains(self, name):
        for channel, primary in self._channels.values():
            if channel.name == name:
                return True
            elif channel.display_names and name in channel.display_names:
                return True

        return False

    @property
    def group(self):
        return self._group

    @group.setter
    def group(self, value: int):
        self._group = value
        for ch in self._channels.values():
            ch.group = value

    def primary_channels(self):
        return [
            index
            for index, (channel, primary) in self._channels.items()
            if primary
        ]

    def __bool__(self):
        return bool(self._channels)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return list(self)[key]
        elif key == -1:
            if self._last is not None:
                return self._last
            else:
                # does not exist and will raise exception
                return self._channels[key]
        else:
            return self._channels[key][0]

    def __iter__(self):
        for channel, primary in self._channels.values():
            if primary:
                yield channel

    def __len__(self):
        return len(self._channels)


def randomized_string(size: int) -> bytes:
    """Get a null-terminated string of length `size`.

    Parameters
    ----------
    size : int
        Target string length.

    Returns
    -------
    string : bytes
        Randomized string.
    """
    return bytes(randint(65, 90) for _ in range(size - 1)) + b"\0"


def is_file_like(obj: object) -> TypeIs[FileLike]:
    """Check if the object is a file-like object.

    For objects to be considered file-like, they must
    be an iterator AND have a 'read' and 'seek' method
    as an attribute.

    Note: file-like objects must be iterable, but
    iterable objects need not be file-like.

    Parameters
    ----------
    obj : object
        The object to check.

    Returns
    -------
    is_file_like : bool
        Whether `obj` has file-like properties.

    Examples
    --------
    >>> buffer = BytesIO(b"data")
    >>> is_file_like(buffer)
    True
    >>> is_file_like([1, 2, 3])
    False
    """
    return isinstance(obj, FileLike) or isinstance(getattr(obj, "file", None), FileLike)


class UniqueDB:
    def __init__(self, sep='_') -> None:
        self._db: dict[str, int] = {}
        self.sep = str(sep)

    def get_unique_name(self, name: str) -> str:
        """Return an available unique name.

        Parameters
        ----------
        name : str
            Name to be made unique.

        Returns
        -------
        unique_name : str
            New unique name.
        """

        if name not in self._db:
            self._db[name] = 0
            return name
        else:
            index = self._db[name]
            self._db[name] = index + 1
            return f"{name}{self.sep}{index}"


def cut_video_stream(stream: bytes, start: float, end: float, fmt: str) -> bytes:
    """Cut video stream from `start` to `end` time.

    Parameters
    ----------
    stream : bytes
        Video file content.
    start : float
        Start time.
    end : float
        End time.

    Returns
    -------
    result : bytes
        Content of cut video.
    """
    with TemporaryDirectory() as tmp:
        in_file = Path(tmp) / f"in{fmt}"
        out_file = Path(tmp) / f"out{fmt}"

        in_file.write_bytes(stream)

        try:
            ret = subprocess.run(
                [
                    "ffmpeg",
                    "-ss",
                    f"{start}",
                    "-i",
                    f"{in_file}",
                    "-to",
                    f"{end}",
                    "-c",
                    "copy",
                    f"{out_file}",
                ],
                capture_output=True,
                check=False,
            )
        except FileNotFoundError:
            result = stream
        else:
            if ret.returncode:
                result = stream
            else:
                result = out_file.read_bytes()

    return result


def get_video_stream_duration(stream: bytes) -> float | None:
    with TemporaryDirectory() as tmp:
        in_file = Path(tmp) / "in"
        in_file.write_bytes(stream)

        try:
            process = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    f"{in_file}",
                ],
                capture_output=True,
                check=False,
            )
            result = float(process.stdout)
        except FileNotFoundError:
            result = None
    return result


class VirtualChannelGroup:
    """Starting with MDF v4.20 it is possible to use remote masters and column
    oriented storage. This means we now have virtual channel groups that can
    span over multiple regular channel groups. This class facilitates the
    handling of these virtual groups.
    """

    __slots__ = (
        "cycles_nr",
        "groups",
        "record_size",
    )

    def __init__(self) -> None:
        self.groups: list[int] = []
        self.record_size = 0
        self.cycles_nr = 0

    def __repr__(self) -> str:
        return f"VirtualChannelGroup(groups={self.groups}, records_size={self.record_size}, cycles_nr={self.cycles_nr})"


def block_fields(obj: object) -> list[str]:
    fields = []
    for attr in dir(obj):
        if attr[:2] + attr[-2:] == "____":
            continue
        try:
            if callable(getattr(obj, attr)):
                continue
            fields.append(f"{attr}:{getattr(obj, attr)}")
        except AttributeError:
            continue

    return fields


@overload
def components(
    channel: NDArray[Any],
    channel_name: str,
    unique_names: UniqueDB,
    prefix: str = ...,
    master: Union[NDArray[Any], "pd.Index[Any]"] | None = ...,
    only_basenames: bool = ...,
    use_polars: Literal[False] = ...,
) -> Iterator[tuple[str, "pd.Series[Any]"]]: ...


@overload
def components(
    channel: NDArray[Any],
    channel_name: str,
    unique_names: UniqueDB,
    prefix: str = ...,
    master: Union[NDArray[Any], "pd.Index[Any]"] | None = ...,
    only_basenames: bool = ...,
    *,
    use_polars: Literal[True],
) -> Iterator[tuple[str, "list[object]"]]: ...


def components(
    channel: NDArray[Any],
    channel_name: str,
    unique_names: UniqueDB,
    prefix: str = "",
    master: Union[NDArray[Any], "pd.Index[Any]"] | None = None,
    only_basenames: bool = False,
    use_polars: bool = False,
) -> Iterator[tuple[str, Union["pd.Series[Any]", list[object]]]]:
    """Yield pandas Series and unique name based on the ndarray object.

    Parameters
    ----------
    channel : np.ndarray
        Channel to be used for Series.
    channel_name : str
        Channel name.
    unique_names : UniqueDB
        Unique names object.
    prefix : str, optional
        Prefix used in case of nested recarrays.
    master : np.ndarray | pd.Index, optional
        Optional index for the Series.
    only_basenames : bool, default False
        Use just the field names, without prefix, for structures and channel
        arrays.

        .. versionadded:: 5.13.0

    use_polars : bool, default False
        Use polars.

        .. versionadded:: 8.1.0

    Yields
    ------
    name, series : (str, values)
        Tuple of unique name and values.
    """
    names = channel.dtype.names

    # channel arrays
    if names and names[0] == channel_name:
        name = names[0]

        if not only_basenames:
            if prefix:
                name_ = unique_names.get_unique_name(f"{prefix}.{name}")
            else:
                name_ = unique_names.get_unique_name(name)
        else:
            name_ = unique_names.get_unique_name(name)

        samples = channel[name]
        if samples.dtype.byteorder not in target_byte_order:
            samples = samples.byteswap().view(samples.dtype.newbyteorder())

        if len(samples.shape) > 1:
            values = (
                list(samples)
                if use_polars
                else Series(
                    list(samples),
                    index=master,
                )
            )
        elif not use_polars:
            values = Series(
                samples,
                index=master,
            )

        yield name_, values

        for name in names[1:] if names else ():
            samples = channel[name]

            if samples.dtype.byteorder not in target_byte_order:
                samples = samples.byteswap().view(samples.dtype.newbyteorder())

            if not only_basenames:
                axis_name = unique_names.get_unique_name(f"{name_}.{name}")
            else:
                axis_name = unique_names.get_unique_name(name)
            if len(samples.shape) > 1:
                values = (
                    list(samples)
                    if use_polars
                    else Series(
                        list(samples),
                        index=master,
                    )
                )
            elif not use_polars:
                values = Series(
                    samples,
                    index=master,
                )

            yield axis_name, values

    # structure composition
    else:
        for name in channel.dtype.names or ():
            samples = channel[name]

            if samples.dtype.names:
                yield from components(
                    samples,
                    name,
                    unique_names,
                    prefix=f"{prefix}.{channel_name}" if prefix else f"{channel_name}",
                    master=master,
                    only_basenames=only_basenames,
                )

            else:
                if samples.dtype.byteorder not in target_byte_order:
                    samples = samples.byteswap().view(samples.dtype.newbyteorder())

                if not only_basenames:
                    name_ = unique_names.get_unique_name(
                        f"{prefix}.{channel_name}.{name}" if prefix else f"{channel_name}.{name}"
                    )
                else:
                    name_ = unique_names.get_unique_name(name)
                if len(samples.shape) > 1:
                    values = (
                        list(samples)
                        if use_polars
                        else Series(
                            list(samples),
                            index=master,
                        )
                    )
                elif not use_polars:
                    values = Series(
                        samples,
                        index=master,
                    )

                yield name_, values


class DataBlockInfo:
    __slots__ = (
        "address",
        "block_limit",
        "block_type",
        "compressed_size",
        "first_timestamp",
        "invalidation_block",
        "last_timestamp",
        "location",
        "original_size",
        "param",
    )

    def __init__(
        self,
        address: int,
        block_type: int,
        original_size: int,
        compressed_size: int,
        param: int,
        invalidation_block: Optional["InvalidationBlockInfo"] = None,
        block_limit: int | None = None,
        first_timestamp: bytes | None = None,
        last_timestamp: bytes | None = None,
        location: int = v4c.LOCATION_ORIGINAL_FILE,
    ) -> None:
        self.address = address
        self.block_type = block_type
        self.original_size = original_size or 0
        self.compressed_size = compressed_size or 0
        self.param = param or 0
        self.invalidation_block = invalidation_block
        self.block_limit = block_limit
        self.first_timestamp = first_timestamp
        self.last_timestamp = last_timestamp
        self.location = location

    def __repr__(self) -> str:
        return (
            f"DataBlockInfo(address=0x{self.address:X}, "
            f"block_type={self.block_type}, "
            f"original_size={self.original_size}, "
            f"compressed_size={self.compressed_size}, "
            f"param={self.param}, "
            f"invalidation_block={self.invalidation_block}, "
            f"block_limit={self.block_limit}, "
            f"first_timestamp={self.first_timestamp!r}, "
            f"last_timestamp={self.last_timestamp!r},"
            f"location={self.location!r})"
        )


class Fragment:
    def __init__(
        self,
        data: bytes | bytearray,
        record_offset: int = -1,
        record_count: int = -1,
        invalidation_data: bytes | bytearray | None = None,
        is_record: bool = True,
    ) -> None:
        self.data = data
        self.record_count = record_count
        self.record_offset = record_offset
        self.invalidation_data = invalidation_data
        self.is_record = is_record

    def __repr__(self) -> str:
        return (
            f"FragmentInfo({len(self.data)} bytes, "
            f"record_offset={self.record_offset}, "
            f"record_count={self.record_count}, "
            f"is_record={self.is_record})"
        )


class InvalidationBlockInfo(DataBlockInfo):
    __slots__ = ("all_valid",)

    def __init__(
        self,
        address: int,
        block_type: int,
        original_size: int,
        compressed_size: int,
        param: int,
        all_valid: bool = False,
        block_limit: int | None = None,
    ) -> None:
        super().__init__(address, block_type, original_size, compressed_size, param, block_limit=block_limit)
        self.all_valid = all_valid

    def __repr__(self) -> str:
        return (
            f"InvalidationBlockInfo(address=0x{self.address:X}, "
            f"block_type={self.block_type}, "
            f"original_size={self.original_size}, "
            f"compressed_size={self.compressed_size}, "
            f"param={self.param}, "
            f"all_valid={self.all_valid}, "
            f"block_limit={self.block_limit})"
        )


class SignalDataBlockInfo:
    __slots__ = (
        "address",
        "block_type",
        "compressed_size",
        "location",
        "original_size",
        "param",
    )

    def __init__(
        self,
        address: int,
        original_size: int,
        block_type: int = v4c.DT_BLOCK,
        param: int = 0,
        compressed_size: int | None = None,
        location: int = v4c.LOCATION_ORIGINAL_FILE,
    ) -> None:
        self.address = address
        self.compressed_size = compressed_size or original_size
        self.block_type = block_type
        self.original_size = original_size
        self.param = param
        self.location = location

    def __repr__(self) -> str:
        return (
            f"SignalDataBlockInfo(address=0x{self.address:X}, "
            f"original_size={self.original_size}, "
            f"compressed_size={self.compressed_size}, "
            f"block_type={self.block_type})"
        )


def get_fields(obj: object) -> list[str]:
    fields: list[str] = []
    for attr in dir(obj):
        if attr[:2] + attr[-2:] == "____":
            continue
        try:
            if callable(getattr(obj, attr)):
                continue
            fields.append(attr)
        except AttributeError:
            continue
    return fields


# code snippet taken from https://www.kaggle.com/arjanso/reducing-dataframe-memory-size-by-65
def downcast(array: NDArray[Any]) -> NDArray[Any]:
    kind = array.dtype.kind
    if kind == "f":
        array = array.astype(np.float32)
    elif kind in "ui":
        min_ = array.min()
        max_ = array.max()
        if min_ >= 0:
            if max_ < 255:
                array = array.astype(np.uint8)
            elif max_ < 65535:
                array = array.astype(np.uint16)
            elif max_ < 4294967295:
                array = array.astype(np.uint32)
            else:
                array = array.astype(np.uint64)
        else:
            if min_ > np.iinfo(np.int8).min and max_ < np.iinfo(np.int8).max:
                array = array.astype(np.int8)
            elif min_ > np.iinfo(np.int16).min and max_ < np.iinfo(np.int16).max:
                array = array.astype(np.int16)
            elif min_ > np.iinfo(np.int32).min and max_ < np.iinfo(np.int32).max:
                array = array.astype(np.int32)
            elif min_ > np.iinfo(np.int64).min and max_ < np.iinfo(np.int64).max:
                array = array.astype(np.int64)

    return array


def lookup_keys(keys: list[Any]) -> NDArray[Any]:
    """Keys of a value to text table as array for ``np.searchsorted``.

    Python ints above int64 (64-bit DBC values) stay exact as uint64, NumPy would infer float64 for them.
    Whole keys within int64 use int64, which is searched faster than float64.
    """
    if keys and all(isinstance(key, int) for key in keys) and min(keys) >= 0 and 2**63 - 1 < max(keys) <= 2**64 - 1:
        return np.array(keys, dtype="<u8")
    if all(-(2**63) <= key < 2**63 and key % 1 == 0 for key in keys):
        return np.array([int(key) for key in keys], dtype="<i8")
    return np.array(keys)


# the functions numexpr knows, plus the short names of the inverse functions, ln and pow, which sympy maps to NumPy
FORMULA_FUNCTIONS: Final = frozenset(
    "abs arccos arccosh arcsin arcsinh arctan arctan2 arctanh ceil complex conj contains copy copysign cos cosh exp "
    "expm1 floor fmod hypot imag isfinite isinf isnan log log10 log1p log2 max maximum min minimum nextafter ones_like "
    "prod real round sign signbit sin sinh sqrt sum tan tanh trunc where "
    "acos acosh asin asinh atan atan2 atanh ln pow".split()
)


def is_plain_formula(formula: str, variable: str) -> bool:
    """Check that a conversion formula holds only numbers, the variable, ``INF``, ``NaN``,
    operators and calls of ``FORMULA_FUNCTIONS``.

    ``sympy.lambdify`` runs the text it gets as Python code, so formula text read from a file
    must pass this check first.
    """
    try:
        # sympify removes line breaks before parsing, so check the same text
        tree = ast.parse(formula.replace("\n", "").strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return False
    names = FORMULA_FUNCTIONS | {variable, "INF", "NaN"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id not in names:
                return False
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FORMULA_FUNCTIONS or node.keywords:
                return False
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, complex)):
                return False
        # operator nodes and the Load context are not ast.expr and need no check
        elif isinstance(node, ast.expr) and not isinstance(node, (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare)):
            return False
    return True


def _csv_int2bin(val: int) -> str:
    """Format CAN id as bin.

    100 -> 1100100
    """

    return f"{val:b}"


csv_int2bin = np.vectorize(_csv_int2bin, otypes=[str])


def _csv_int2hex(val: "pd.Series[int]") -> str:
    """Format CAN id as hex.

    100 -> 64
    """

    return f"{val:X}"


csv_int2hex = np.vectorize(_csv_int2hex, otypes=[str])


def _csv_bytearray2hex(val: NDArray[Any], size: int | None = None) -> str:
    """Format CAN payload as hex strings.

    b'\xa2\xc3\x08' -> A2 C3 08
    """
    if size is not None:
        hex_val = typing.cast(bytes, val.tobytes())[:size].hex(" ", 1).upper()  # type: ignore[redundant-cast, unused-ignore]
    else:
        try:
            hex_val = typing.cast(bytes, val.tobytes()).hex(" ", 1).upper()  # type: ignore[redundant-cast, unused-ignore]
        except:
            hex_val = "●"

    return hex_val


csv_bytearray2hex = np.vectorize(_csv_bytearray2hex, otypes=[str])


def pandas_query_compatible(name: str) -> str:
    """Adjust column name for usage in DataFrame query string."""

    for c in ".$[]: ":
        name = name.replace(c, "_")

    if name.startswith(tuple(string.digits)):
        name = "file_" + name

    pandas_module = importlib.import_module("pandas")
    if hasattr(pandas_module, name):
        name = f"{name}__"

    return name


class _Kwargs(TypedDict, total=False):
    fd: bool
    load_flat: bool
    cluster_name: str


def load_can_database(
    path: StrPath, contents: bytes | str | None = None, **kwargs: Unpack[_Kwargs]
) -> CanMatrix | None:
    """

    Parameters
    ----------
    path : str | path-like
        Database path.
    contents : bytes | str, optional
        Optional database content.
    fd : bool, optional
        If supplied, only buses with the same FD kind will be loaded.
    load_flat : bool, optional
        If True, all the CAN messages found in multiple buses will be contained
        in the CAN database object. By default the first bus will be returned.
    cluster_name : str, optional
        If supplied, load just the clusters with this name.

    Returns
    -------
    db : canmatrix.CanMatrix | None
        CAN database object or None.
    """
    path = Path(path)
    import_type = path.suffix.lstrip(".").lower()

    if contents is not None and import_type == "ldf":
        # canmatrix reads .ldf files only by file name, so the contents are loaded
        # from a temporary file instead of opening the given path
        with TemporaryDirectory() as folder:
            temporary_path = Path(folder) / "database.ldf"
            temporary_path.write_bytes(contents.encode() if isinstance(contents, str) else contents)
            return load_can_database(temporary_path, **kwargs)

    try:
        if contents is None:
            dbs = canmatrix.formats.loadp(str(path), import_type=import_type, key="db", **kwargs)
        else:
            dbs = canmatrix.formats.loads(contents, import_type=import_type, key="db", **kwargs)
    except UnicodeDecodeError:
        if contents is None:
            contents = path.read_bytes()

        encoding = detect(contents)["encoding"]

        if encoding:
            try:
                dbs = canmatrix.formats.loads(
                    contents,
                    import_type=import_type,
                    key="db",
                    encoding=encoding,
                    **kwargs,
                )
            except:
                dbs = None

    if dbs:
        # filter only CAN clusters
        dbs = {name: db for name, db in dbs.items() if db.type == matrix_class.CAN}

    if dbs:
        cluster_name = kwargs.get("cluster_name", None)
        if cluster_name is not None:
            dbs = {name: db for name, db in dbs.items() if name == cluster_name}

        if "fd" in kwargs:
            fd = kwargs["fd"]
            dbs = {name: db for name, db in dbs.items() if db.contains_fd == fd}

        if kwargs.get("load_flat", False):
            can_matrix, *rest = list(dbs.values())
            can_matrix.merge(rest)

        else:
            first_bus = list(dbs)[0]
            can_matrix = dbs[first_bus]
    else:
        can_matrix = None

    return can_matrix


def all_blocks_addresses(obj: FileLike | mmap.mmap) -> tuple[dict[int, bytes], dict[bytes, list[int]], list[int]]:
    DG = "DG\x00\x00\x00\x00\x40\x00\x00\x00\x00\x00\x00\x00\x04\x00\x00\x00\x00\x00\x00\x00"
    others = "(D[VTZIL]|AT|C[AGHNC]|EV|FH|HL|LD|MD|R[DVI]|S[IRD]|TX|GD)\x00\x00\x00\x00"
    pattern = re.compile(
        f"(?P<block>##({DG}|{others}))".encode("ascii"),
        re.DOTALL | re.MULTILINE,
    )

    try:
        obj.seek(0)
    except:
        pass

    source: Buffer | bytes
    if isinstance(obj, Buffer):
        re.search(pattern, obj)
        source = obj
    else:
        source = obj.read()

    addresses: list[int] = []
    block_groups: dict[bytes, list[int]] = {}
    blocks: dict[int, bytes] = {}

    for match in re.finditer(pattern, source):
        btype: bytes = match.group("block")[:4]
        start = match.start()

        if start % 8:
            continue

        btype_addresses = block_groups.setdefault(btype, [])
        btype_addresses.append(start)
        addresses.append(start)
        blocks[start] = btype

    return blocks, block_groups, addresses


def plausible_timestamps(
    t: NDArray[Any],
    minimum: float,
    maximum: float,
    exp_min: int = -15,
    exp_max: int = 15,
) -> tuple[bool, NDArray[bool_]]:
    """Check if the timestamps are plausible.

    Parameters
    ----------
    t : np.ndarray
        Timestamps array.
    minimum : float
        Minimum plausible timestamp.
    maximum : float
        Maximum plausible timestamp.
    exp_min : int, default -15
        Minimum plausible exponent used for the timestamps float values.
    exp_max : int, default 15
        Maximum plausible exponent used for the timestamps float values.

    Returns
    -------
    all_ok, idx : (bool, np.ndarray)
        The `all_ok` flag to indicate if all the timestamps are ok; this can
        be checked before applying the indexing array.
    """

    exps = np.log10(t)
    idx = (~np.isnan(t)) & (~np.isinf(t)) & (t >= minimum) & (t <= maximum) & (t == 0) | (
        (exps >= exp_min) & (exps <= exp_max)
    )
    if not np.all(idx):
        all_ok = False
        return all_ok, idx
    else:
        all_ok = True
        return all_ok, idx


table = str.maketrans(
    {
        "<": "&lt;",
        ">": "&gt;",
        "&": "&amp;",
        "'": "&apos;",
        '"': "&quot;",
    }
)


def escape_xml_string(string: str) -> str:
    return string.translate(table)


class SignalFlags:
    no_flags = 0x0
    user_defined_comment = 0x1
    user_defined_conversion = 0x2
    user_defined_unit = 0x4
    user_defined_name = 0x8
    stream_sync = 0x10
    computed = 0x20
    virtual = 0x40
    virtual_master = 0x80
    scale_axis = 0x100


_Params = ParamSpec("_Params")
_Ret = TypeVar("_Ret")


def timeit(func: Callable[_Params, _Ret]) -> Callable[_Params, _Ret]:
    @wraps(func)
    def timed(*args: _Params.args, **kwargs: _Params.kwargs) -> _Ret:
        t1 = perf_counter()
        ret = func(*args, **kwargs)
        t2 = perf_counter()
        delta = t2 - t1
        if delta >= 1e-3:
            print(f"CALL {func.__qualname__}: {delta * 1e3:.3f} ms")
        else:
            print(f"CALL {func.__qualname__}: {delta * 1e6:.3f} us")
        return ret

    return timed


class Timer:
    def __init__(self, name: str = "") -> None:
        self.name = name or str(id(self))
        self.count = 0
        self.total_time = 0.0

    def __enter__(self) -> "Timer":
        now = perf_counter()
        self.start = now
        return self

    def __exit__(
        self, type: type[BaseException] | None, value: BaseException | None, traceback: TracebackType | None
    ) -> None:
        now = perf_counter()
        self.total_time += now - self.start
        self.count += 1

    def display(self) -> None:
        if self.count:
            for factor, r, unit in ((1e3, 3, "ms"), (1e6, 6, "us"), (1e9, 9, "ns")):
                tpi = round(self.total_time / self.count, r)
                if tpi:
                    break
            print(f"""TIMER {self.name}:
\t* {self.count} iterations in {self.total_time * 1000:.3f}ms
\t* {self.count / self.total_time:.3f} iter/s
\t* {self.total_time / self.count * factor:.3f} {unit}/iter""")
        else:
            print(f"TIMER {self.name}:\n\t* inactive")


def handle_incomplete_block(address: int, file_limit: int | float, file: StrPath | None = None) -> None:
    if file is None:
        file = "The file"
    else:
        file = Path(file).name

    msg = f"Incomplete block at 0x{address:x} exceeds the file size 0x{int(file_limit):x}. {file} might be corrupted or partially written."
    logger.warning(msg)

    if GLOBAL_OPTIONS["raise_on_incomplete_blocks"]:
        raise MdfException(msg)


if sys.platform == "win32":

    class NamedTemporaryFile:
        def __init__(self, mode="w+b", dir=None):
            if dir is None:
                self.dir = Path(gettempdir())
            else:
                self.dir = Path(dir)

            self.name = str(self.dir / os.urandom(6).hex())
            self.mode = "w+b"
            self.file = os.open(self.name, os.O_CREAT | os.O_RDWR | os.O_BINARY | os.O_RANDOM)
            self._closed = False
            self._last_address = 0
            self._read_start = 0
            self._read_buffer = b""

        def close(self):
            os.close(self.file)
            self._closed = True
            Path(self.name).unlink()

        def closed(self):
            return self._closed

        def fileno(self):
            return self.file

        def flush(self):
            return os.fsync(self.file)

        def isatty(self):
            return os.isatty(self.file)

        def __iter__(self):
            while byte := os.read(self.file, 1):
                yield byte

        def peek(self, size=0):
            pos = self.tell()
            data = os.read(self.file, size)
            self.seek(pos)
            return data

        @property
        def raw(self):
            return None

        def read(self, size=-1):
            if size == -1:
                pos = self.tell()
                self.seek(0, os.SEEK_END)
                size = self.tell() - pos
                self.seek(pos)

            return os.read(self.file, size)

        def read_at(self, address: int, size: int) -> bytes:
            """Read a block by address. The file position afterwards is unspecified.

            When blocks are read in order and lie close together, more data is read at once.
            """
            distance = address - self._last_address
            self._last_address = address

            offset = address - self._read_start
            if offset >= 0 and offset + size <= len(self._read_buffer):
                return self._read_buffer[offset : offset + size]

            self.seek(address)
            if size <= 4096 and 0 < distance <= 4096:
                self._read_buffer = self.read(65536)
                self._read_start = address
                return self._read_buffer[:size]
            return self.read(size)

        def read1(self):
            return os.read(self.file, 1)

        def readable(self):
            return True

        def readinto(self, buffer):
            buffer[:] = self.read()

        def readinto1(self, buffer):
            buffer[:1] = self.read1()

        def readline(self):
            return b""

        def readlines(self):
            return []

        def seek(self, target, whence=os.SEEK_SET):
            return os.lseek(self.file, target, whence)

        def seekable(self):
            return True

        def tell(self):
            return os.lseek(self.file, 0, os.SEEK_CUR)

        def truncate(self, length=None):
            if length is not None:
                self._read_buffer = b""
                return os.ftruncate(self.file, length)

        def writeable(self):
            return True

        def write(self, buffer):
            self._read_buffer = b""
            return os.write(self.file, buffer)

        def writelines(self, lines):
            for line in lines:
                return self.write(line)


def validate_blocks(blocks: list[DataBlockInfo], record_size: int, file_limit: int | None) -> bool:
    location = None
    size = 0
    for block in blocks:
        if location is None:
            location = block.location
        elif location != block.location:
            return False

        if block.original_size % record_size or block.invalidation_block is not None:
            return False

        # the native reader trusts the block sizes, broken ones are read by the regular path
        if (
            not 0 <= block.original_size < 2**63
            or block.compressed_size < 0
            or (file_limit is not None and block.address + block.compressed_size > file_limit)
            or (
                block.block_type in (v4c.DZ_BLOCK_TRANSPOSED, v4c.DZ_BLOCK_LZ_TRANSPOSED, v4c.DZ_BLOCK_ZSTD_TRANSPOSED)
                and block.param <= 0
            )
        ):
            return False

        size += block.original_size

    if size < 200 * 1024 * 1024:
        return False
    else:
        return True


def astype(arr, dtype):

    if isinstance(arr, np.ndarray):
        is_array = True
    else:
        is_array = False
        sig = arr.copy()
        arr = sig.samples

    conv = None
    if arr.dtype.metadata:
        conv = arr.dtype.metadata.get("conversion", None)

    if conv:
        try:
            vals = conv.convert(arr).astype(dtype)
        except:
            vals = arr.astype(dtype)
    else:
        vals = arr.astype(dtype)

    if is_array:
        return vals
    else:
        sig.samples = vals
        return sig


NoRecordInfo = (None, 0, 0)


def replace_metadata(dtype, name, attribute, value, current_name=""):
    if dtype.fields:
        new_dt = {
            "names": [],
            "formats": [],
            "offsets": [],
            "itemsize": dtype.itemsize,
        }
        for fname, (dt, offset, *_) in dtype.fields.items():
            new_dt["names"].append(fname)
            new_dt["offsets"].append(offset)
            new_dt["formats"].append(replace_metadata(dt, name, attribute, value, fname))

        if old_metadata := (dtype.metadata or dtype.base.metadata):
            return np.dtype(new_dt, metadata=dict(old_metadata))
        else:
            return np.dtype(new_dt)

    else:
        if current_name and current_name != name:
            return dtype
        else:
            metadata = dict(dtype.metadata or dtype.base.metadata or {})
            metadata[attribute] = value
            return np.dtype(np.lib.format.drop_metadata(dtype), metadata=metadata)

