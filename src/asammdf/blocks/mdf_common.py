from abc import ABC
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from functools import wraps
import logging
from math import ceil
from pathlib import Path
import typing
from typing import Any, Concatenate, Generic, Required

import numpy as np
from numpy.typing import DTypeLike, NDArray
from typing_extensions import TypedDict, TypeVar

from . import v2_v3_blocks as v3b
from . import v4_blocks as v4b
from . import v4_constants as v4c
from .compression_utils import decompress, lz_compress
from .options import GLOBAL_OPTIONS
from .types import DbcFileType, StrPath
from .utils import (
    ChannelsDB,
    ChannelsStore,
    DataBlockInfo,
    InvalidationBlockInfo,
    MdfException,
    SignalDataBlockInfo,
)

logger = logging.getLogger("asammdf")

__all__ = ["MDF_Common"]


class MdfKwargs(TypedDict, total=False):
    temporary_folder: StrPath | None
    raise_on_multiple_occurrences: bool
    use_display_names: bool
    fill_0_for_missing_computation_channels: bool
    remove_source_from_channel_names: bool
    password: str | None
    progress: Callable[[int, int], None] | Any
    callback: Callable[[int, int], None] | Any


class MdfCommonKwargs(MdfKwargs, total=False):
    original_name: Required[str | Path | None]
    __internal__: bool


_DG = TypeVar("_DG", v3b.DataGroup, v4b.DataGroup)
_CG = TypeVar("_CG", v3b.ChannelGroup, v4b.ChannelGroup)
_CN = TypeVar("_CN", v3b.Channel, v4b.Channel)
_CD = TypeVar("_CD", v3b.ChannelDependency, list[v4b.ChannelArrayBlock] | list[tuple[int, int]])
_ST = TypeVar("_ST", list[int], list[int] | list[tuple[int, int]] | np.dtype[Any])


class Group(Generic[_DG, _CG, _CN, _CD, _ST]):
    __slots__ = (
        "_channel_dependencies",
        "_data_blocks",
        "_version",
        "_block_size",
        "channel_group",
        "channels",
        "data_group",
        "data_location",
        "last_block",
        "index",
        "read_split_count",
        "record",
        "_record_size",
        "record_size_map",
        "signal_invalidation_bits_nr",
        "signal_types",
        "single_channel_dtype",
        "sorted",
        "string_dtypes",
        "tempfile",
        "trigger",
        "uses_ld",
        "uuid",
    )

    RAW_BLOCK_SIZE = 32 * 1024 * 1024

    def __init__(self, data_group: _DG, index: int = 0, version=4, tempfile=None) -> None:
        self.data_group: _DG = data_group
        self.channel_group: _CG
        self.channels: ChannelsStore = ChannelsStore(index)
        self._channel_dependencies = []
        self.record: list[tuple[np.dtype[Any], int, int, int] | None] | None = None
        self.record_size_map: dict[int, int] = {}
        self.trigger: v3b.TriggerBlock | None = None
        self.sorted: bool
        self.string_dtypes: list[np.dtype[np.bytes_]] = []
        self._data_blocks: list[DataBlockInfo] | Iterator[DataBlockInfo] | tuple[DataBlockInfo] | Exception = []
        self.signal_invalidation_bits_nr: dict[int, int] = {}
        self.signal_types: _ST = []
        self.single_channel_dtype: DTypeLike | None = None
        self.uses_ld = False
        self.read_split_count = 0
        self.uuid = ""
        self.data_location: int
        self.index = index
        self._version = version
        self._record_size = -1
        self._block_size = -1
        self.tempfile = tempfile
        self.last_block = None

    def adjust_cycles(self, cycles):
        channel_group = self.channel_group

        if self.uses_ld:
            record_size = channel_group.samples_byte_nr
            invalidation_size = channel_group.invalidation_bytes_nr
        else:
            record_size = channel_group.samples_byte_nr + channel_group.invalidation_bytes_nr
            invalidation_size = 0

        current_cycles = channel_group.cycles_nr

        if cycles < current_cycles:

            channel_group.cycles_nr = cycles
            delta = record_size * (current_cycles - cycles)
            inval_delta = invalidation_size * (current_cycles - cycles)

            for block in self.data_blocks[::-1]:

                if block.block_limit is not None:
                    size = block.original_size - block.block_limit
                else:
                    size = block.original_size

                if size <= delta:
                    block.block_limit = 0
                    delta -= size

                else:
                    block.block_limit = size - delta
                    delta = 0

                if inval_block := block.invalidation_block:
                    if inval_block.block_limit is not None:
                        size = inval_block.original_size - inval_block.block_limit
                    else:
                        size = inval_block.original_size
    
                    if size <= inval_delta:
                        inval_block.block_limit = 0
                        inval_delta -= size
    
                    else:
                        inval_block.block_limit = size - inval_delta
                        inval_delta = 0

                if delta <= 0:
                    break

    def _add_last_block(self):
        seek = self.tempfile.seek
        write = self.tempfile.write
        tell = self.tempfile.tell

        new_size = self._block_size * 2
        if new_size <= self.RAW_BLOCK_SIZE:
            if self.last_block is not None:
                self.data_blocks.pop()

            self._block_size = new_size

            seek(0, 2)
            address = tell()
            write(bytes(self._block_size))
            self.data_blocks.append(
                DataBlockInfo(
                    address=address,
                    block_type=v4c.DT_BLOCK,
                    original_size=self._block_size,
                    compressed_size=self._block_size,
                    param=self._record_size,
                    location=v4c.LOCATION_TEMPORARY_FILE,
                    block_limit=0,
                )
            )

            self.last_block = self.data_blocks[-1]

            if self.uses_ld:
                address = tell()
                size = self._block_size // self._record_size * self.channel_group.invalidation_bytes_nr
                write(bytes(size))
                self.last_block.invalidation_block = InvalidationBlockInfo(
                    address=address,
                    block_type=v4c.DT_BLOCK,
                    original_size=size,
                    compressed_size=size,
                    param=0,
                    location=v4c.LOCATION_TEMPORARY_FILE,
                    block_limit=0,
                )

    def add_records(self, samples_bytes : bytes | bytearray, invalidation_bytes: bytes | bytearray = b''):
        if self.tempfile is None:
            raise Exception('cannot add records to existing file')
        
        size = len(samples_bytes)
        invalidation_size = len(invalidation_bytes)
        invalidation_bytes_nr = self.channel_group.invalidation_bytes_nr

        record_size = self.record_size()
        added_cycles, remainder = divmod(size, record_size)
        if remainder:
            raise MdfException(
                f"extend new data size mismatch: group {index=} has {record_size=}, but new data has {size=}"
            )
        if self.uses_ld:
            if added_cycles * invalidation_bytes_nr != invalidation_size:
                raise MdfException(
                    f"extend new invalidation data size mismatch: group index={self.index} has {invalidation_bytes_nr=}, but new invalidataion data has {invalidation_size=}"
                )

        if size:
            seek = self.tempfile.seek
            write = self.tempfile.write
            tell = self.tempfile.tell
            read = self.tempfile.read

            if not self.data_blocks:
                self._add_last_block()

            while size:
                available = self._block_size - self.last_block.block_limit

                if size >= available:
                    pos = len(self.data_blocks) - 1
                    seek(self.last_block.address)
                    data = lz_compress(
                        read(self.last_block.block_limit) + samples_bytes[:available],
                        store_size=True
                    )

                    seek(0, 2)
                    data_address = tell()
                    write(data)

                    new_data_block = DataBlockInfo(
                        address=data_address,
                        block_type=v4c.DZ_BLOCK_LZ,
                        original_size=self._block_size,
                        compressed_size=len(data),
                        param=self._record_size,
                        location=v4c.LOCATION_TEMPORARY_FILE,
                    )

                    self.data_blocks.insert(pos, new_data_block)

                    self.last_block.block_limit = 0

                    samples_bytes = samples_bytes[available:]
                    size -= available

                    if self.uses_ld:
                        invalidation_block = self.last_block.invalidation_block
                        seek(invalidation_block.address)
                        available = invalidation_block.original_size - invalidation_block.block_limit
                        data = lz_compress(
                            read(invalidation_block.block_limit) + invalidation_bytes[:available],
                            store_size=True
                        )
    
                        seek(0, 2)
                        data_address = tell()
                        write(data)
    
                        new_inval_block = InvalidationBlockInfo(
                            address=data_address,
                            block_type=v4c.DZ_BLOCK_LZ,
                            original_size=invalidation_block.original_size,
                            compressed_size=len(data),
                            param=0,
                            location=v4c.LOCATION_TEMPORARY_FILE,
                        )

                        new_data_block.invalidation_block = new_inval_block
    
                        invalidation_block.block_limit = 0
    
                        invalidation_bytes = invalidation_bytes[available:]
                        invalidation_size -= available

                    self._add_last_block()

                else:
                    seek(self.last_block.address + self.last_block.block_limit)
                    write(samples_bytes)
                    self.last_block.block_limit += size
                    size = 0

                    if self.uses_ld:
                        seek(self.last_block.invalidation_block.address + self.last_block.invalidation_block.block_limit)
                        write(invalidation_bytes)
                        self.last_block.invalidation_block.block_limit += invalidation_size
                        invalidation_size = 0

            self.channel_group.cycles_nr += added_cycles

    def cycles(self):

        total_size = 0
        for block in self.data_blocks:
            if block.block_limit is not None:
                total_size += block.block_limit
            else:
                total_size += block.original_size

        record_size = self.record_size()
        if record_size:
            return min(self.channel_group.cycles_nr, total_size // record_size)
        else:
            return self.channel_group.cycles_nr

    @property
    def data_blocks(self):
        if not isinstance(self._data_blocks, list):
            if isinstance(self._data_blocks, Exception):
                raise self._data_blocks.with_traceback(None)
            try:
                self._data_blocks = list(self._data_blocks)
            except Exception as exc:
                # the generator is exhausted now, so keep the error for the next access
                self._data_blocks = exc
                raise
        return self._data_blocks

    @data_blocks.setter
    def data_blocks(self, info: list[DataBlockInfo] | Iterator[DataBlockInfo] | tuple[DataBlockInfo]) -> None:
        self._data_blocks = info

    @property
    def channel_dependencies(self):
        if self._version < 4:
            return self._channel_dependencies
        else:
            raise Exception("Group.channel_dependencies is not available for MDF >= 4.0")

    @channel_dependencies.setter
    def channel_dependencies(self, vals):
        if self._version< 4:
            self._channel_dependencies = vals
        else:
            raise Exception("Group.channel_dependencies is not available for MDF >= 4.0")

    def __contains__(self, item: str) -> bool:
        return hasattr(self, item)

    def clear(self) -> None:
        if isinstance(self._data_blocks, list):
            self._data_blocks.clear()
        else:
            self._data_blocks = []
        self.channels.clear()

    def get_data_blocks(self) -> Iterator[DataBlockInfo]:
        yield from self.data_blocks

    def get_signal_data_blocks(self, index: int) -> Iterator[SignalDataBlockInfo]:
        if blocks := self.channels[index].signal_data:
            yield from blocks

    def record_size(self):
        if self._record_size == -1:

            size = self.channel_group.samples_byte_nr
            if not self.uses_ld and self._version >= 4:
                size += self.channel_group.invalidation_bytes_nr

            self._record_size = size

            self._block_size = (256 * 1024) // size * size

        return self._record_size


GroupV3 = Group[v3b.DataGroup, v3b.ChannelGroup, v3b.Channel, v3b.ChannelDependency, list[int]]
GroupV4 = Group[
    v4b.DataGroup,
    v4b.ChannelGroup,
    v4b.Channel,
    list[v4b.ChannelArrayBlock] | list[tuple[int, int]],
    list[int] | list[tuple[int, int]] | np.dtype[Any],
]

_Group = TypeVar("_Group", GroupV3, GroupV4)


class DiskCache:

    def __init__(self, max_size=GLOBAL_OPTIONS["max_disk_cache_size"]):
        self.size = 0
        self.max_size = max_size
        self.blocks = {}

    def clear(self):
        self.size = 0
        self.blocks.clear()

    def get(self, stream, info):
        # the same address can be used in the file and in the temporary file
        key = stream, info.address, info.block_limit
        if key in self.blocks:
            return self.blocks[key]

        stream.seek(info.address)
        new_data = stream.read(info.compressed_size)

        if info.block_type:
            new_data = decompress(new_data, info.block_type, info.original_size)

            if info.block_type % 2 == 0:
                # tranposed data
                cols = typing.cast(int, info.param)
                lines = info.original_size // cols
                matrix_size = lines * cols

                if matrix_size != info.original_size:
                    new_data = (
                        np.frombuffer(new_data[:matrix_size], dtype=np.uint8).reshape((cols, lines)).T.tobytes()
                        + new_data[matrix_size:]
                    )
                else:
                    new_data = np.frombuffer(new_data, dtype=np.uint8).reshape((cols, lines)).T.tobytes()

        if info.block_limit is not None:
            new_data = new_data[:info.block_limit]
            size = len(new_data)
        else:
            size = info.original_size

        if size <= self.max_size:
            while size + self.size > self.max_size:

                first_key = next(iter(self.blocks))
                first_data, first_data_size = self.blocks.pop(first_key)
                self.size -= first_data_size

            self.size += size
            self.blocks[key] = new_data, size

        return new_data, size


class MDF_Common(ABC, Generic[_Group]):
    """Common methods for MDF objects."""

    def __init__(self, raise_on_multiple_occurrences: bool) -> None:
        self.groups: list[_Group] = []
        self.channels_db = ChannelsDB()
        self._raise_on_multiple_occurrences = raise_on_multiple_occurrences
        self._disk_cache = DiskCache()

    def _set_temporary_master(self, master: NDArray[Any] | None) -> None:
        self._master = master

    # @lru_cache(maxsize=1024)
    def _validate_channel_selection(
        self,
        name: str | None = None,
        group: int | None = None,
        index: int | None = None,
    ) -> tuple[int, int]:
        """Validate channel selection.

        The channel can be specified in two ways:

        * Using the first positional argument `name`.

          * If there are multiple occurrences for this channel, then the `group`
            and `index` arguments can be used to select a specific group.
          * If there are multiple occurrences for this channel and either the
            `group` or `index` arguments is None, then a warning is issued.

        * Using the group number (keyword argument `group`) and the channel
          number (keyword argument `index`). Use `info` method for group and
          channel numbers.

        Parameters
        ----------
        name : str, optional
            Name of channel.
        group : int, optional
            0-based group index.
        index : int, optional
            0-based channel index.

        Returns
        -------
        group_index, channel_index : (int, int)
            Selected channel's group and channel index.

        Raises
        ------
        MdfException
            * if the channel name is not found
            * if the group index is out of range
            * if the channel index is out of range
            * if there are multiple channel occurrences in the file and the
              arguments `name`, `group`, `index` are ambiguous. This behaviour
              can be turned off by setting `raise_on_multiple_occurrences` to
              False.
        """

        if name is None:
            if group is None or index is None:
                message = 'Invalid arguments for channel selection: must give "name" or, "group" and "index"'
                raise MdfException(message)
            else:
                gp_nr, ch_nr = group, index
                if ch_nr >= 0:
                    try:
                        grp = self.groups[gp_nr]
                    except IndexError:
                        raise MdfException("Group index out of range") from None

                    try:
                        grp.channels[ch_nr]
                    except IndexError:
                        raise MdfException(f"Channel index out of range: {(name, group, index)}") from None
        else:
            if name not in self.channels_db:
                raise MdfException(f'Channel "{name}" not found')
            else:
                if group is None:
                    entries = self.channels_db[name]
                    if len(entries) > 1:
                        if self._raise_on_multiple_occurrences:
                            message = (
                                f'Multiple occurrences for channel "{name}": {entries}. '
                                'Provide both "group" and "index" arguments'
                                " to select another data group"
                            )
                            logger.exception(message)
                            raise MdfException(message)
                        else:
                            message = (
                                f'Multiple occurrences for channel "{name}": {entries}. '
                                "Returning the first occurrence since the MDF object was "
                                "configured to not raise an exception in this case."
                            )
                            logger.warning(message)
                            gp_nr, ch_nr = entries[0]
                    else:
                        gp_nr, ch_nr = entries[0]

                else:
                    if index is not None and index < 0:
                        gp_nr = group
                        ch_nr = index
                    else:
                        if index is None:
                            entries = tuple((gp_nr, ch_nr) for gp_nr, ch_nr in self.channels_db[name] if gp_nr == group)
                            count = len(entries)

                            if count == 1:
                                gp_nr, ch_nr = entries[0]

                            elif count == 0:
                                message = f'Channel "{name}" not found in group {group}'
                                raise MdfException(message)

                            else:
                                if self._raise_on_multiple_occurrences:
                                    message = (
                                        f'Multiple occurrences for channel "{name}": {entries}. '
                                        'Provide both "group" and "index" arguments'
                                        " to select another data group"
                                    )
                                    logger.exception(message)
                                    raise MdfException(message)
                                else:
                                    message = (
                                        f'Multiple occurrences for channel "{name}": {entries}. '
                                        "Returning the first occurrence since the MDF object was "
                                        "configured to not raise an exception in this case."
                                    )
                                    logger.warning(message)
                                    gp_nr, ch_nr = entries[0]
                        else:
                            if (group, index) in self.channels_db[name]:
                                ch_nr = index
                                gp_nr = group
                            else:
                                message = f'Channel "{name}" not found in group {group} at index {index}'
                                raise MdfException(message)

        return gp_nr, ch_nr


class _BusInfo(TypedDict):
    dbc_files: Iterable[DbcFileType]
    unknown_id_count: int


class CanInfo(_BusInfo):
    total_unique_ids: set[tuple[int, bool]]
    not_found_ids: defaultdict[StrPath, list[tuple[tuple[int, bool] | int, str]]]
    found_ids: defaultdict[StrPath, set[tuple[tuple[int, int, bool], str]]]
    unknown_ids: set[int | tuple[int, bool]]
    max_flags: list[list[list[bool]]]


class LinInfo(_BusInfo):
    total_unique_ids: set[tuple[int, ...]]
    not_found_ids: defaultdict[StrPath, list[tuple[int, str]]]
    found_ids: defaultdict[StrPath, set[tuple[tuple[int, bool, bool], str]]]
    unknown_ids: set[int]


class LastCallInfo(TypedDict, total=False):
    CAN: CanInfo
    LIN: LinInfo


def drops_temporary_master[M: MDF_Common[Any], **P, T](
    method: Callable[Concatenate[M, P], Iterator[T]],
) -> Callable[Concatenate[M, P], Iterator[T]]:
    # the fragment loop sets a temporary master, an exception or an early close must not leave it behind
    @wraps(method)
    def wrapper(self: M, /, *args: P.args, **kwargs: P.kwargs) -> Iterator[T]:
        try:
            yield from method(self, *args, **kwargs)
        finally:
            self._set_temporary_master(None)

    return wrapper
