"""A small, safe reader for ".fdd" (freeze-dried data) files.

EMMa ships as .fdd files, the format of the pip package `freeze_dried_data`
by the dataset's first author. We do NOT use that package. Its source
(version 2.6.4, read on 2026-12-20, not installed) shows the format is built
on Python's `pickle`:

    record bytes, record bytes, ..., index bytes, 8-byte index length

  * every record is `pickle.dumps(value)` (optionally compressed);
  * the index is a pickled dict `{key: (start, length)}`; the last 8 bytes of
    the file give the index's length (little-endian);
  * newer versions of the package add "columns" & "splits", may fall back to
    `dill`, & can store functions in the file.

`pickle.loads` on a file from the internet can run any code the file's
author chose: a pickle is a small program, & its GLOBAL / REDUCE instructions
import & call Python functions. So this reader:

  1. never calls `pickle.loads` or the package's loader;
  2. unpickles with `SafeUnpickler`, whose `find_class` refuses EVERY import
     that is not on an explicit allow-list (empty by default: plain dicts,
     lists, tuples, strings, numbers, bytes, None & booleans need no import);
  3. reads numpy arrays through stand-ins of our own (`NUMPY_STANDINS`), so
     not even numpy's unpickling code is called by the file;
  4. offers `pickle_imports` to list what a pickle WOULD import, without
     running it, so a new file can be inspected before anything is loaded.

What this does not protect against: a huge or deeply nested pickle that
exhausts memory. Sizes are checked against the file's size, nothing more.
"""

import io
import os
import pickle
import pickletools
import zlib

import numpy as np

# The old format's key for file-level properties, stored inside the index.
CUSTOM_TAG = "FDD_CUSTOM_ATTRIBUTES"

# Opcodes that import a name. Everything dangerous in a pickle starts with one.
_IMPORT_OPCODES = {"GLOBAL", "STACK_GLOBAL", "INST"}
# Opcodes that only make sense after an import (calling or building objects).
_CALL_OPCODES = {"REDUCE", "BUILD", "NEWOBJ", "NEWOBJ_EX", "OBJ", "INST", "EXT1", "EXT2", "EXT4",
                 "PERSID", "BINPERSID"}


class FddError(ValueError):
    """The file is not a readable .fdd file. The message says why."""


class UnsafePickle(pickle.UnpicklingError):
    """A pickle tried to import something that is not on the allow-list."""


# ---- numpy arrays without numpy's unpickling code --------------------------------
# EMMa's records hold small numpy arrays. A pickled array asks to import
# numpy.core.multiarray._reconstruct (or .scalar), numpy.ndarray & numpy.dtype. Rather than
# let the file call into numpy, those names are answered with the
# stand-ins below, which only record what the pickle hands them. The array is
# then built here, from the raw bytes, & only for plain number types.
_SIMPLE_DTYPES = {"f2", "f4", "f8", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "b1"}


class _DTypeStub:
    """Stands in for numpy.dtype: remembers the type code & byte order."""

    def __init__(self, code, align=False, copy=True):
        if code not in _SIMPLE_DTYPES:
            raise UnsafePickle(f"refused numpy dtype {code!r}: only plain number types are read")
        self.code, self.order = code, "="

    def __setstate__(self, state):
        order = state[1] if isinstance(state, tuple) and len(state) > 1 else "="
        if order not in ("<", ">", "=", "|"):
            raise UnsafePickle(f"refused numpy byte order {order!r}")
        self.order = order


class _ArrayStub:
    """Stands in for numpy.ndarray while unpickling; `array` is the result."""

    array = None

    def __setstate__(self, state):
        if not (isinstance(state, tuple) and len(state) == 5):
            raise UnsafePickle("unexpected numpy array state")
        _version, shape, dtype, fortran, data = state
        if not (isinstance(dtype, _DTypeStub) and isinstance(data, bytes)
                and isinstance(shape, tuple) and all(isinstance(n, int) for n in shape)):
            raise UnsafePickle("unexpected numpy array state")
        order = "" if dtype.order in ("=", "|") else dtype.order
        flat = np.frombuffer(data, dtype=np.dtype(order + dtype.code))
        self.array = flat.reshape(shape, order="F" if fortran else "C").copy()


def _reconstruct_stub(cls, shape, typecode):
    if cls is not _ArrayStub:
        raise UnsafePickle("numpy _reconstruct asked for something other than an ndarray")
    return _ArrayStub()


def _scalar_stub(dtype, data):
    """Stands in for numpy.core.multiarray.scalar: one number, from its bytes."""
    if not (isinstance(dtype, _DTypeStub) and isinstance(data, bytes)):
        raise UnsafePickle("unexpected numpy scalar")
    order = "" if dtype.order in ("=", "|") else dtype.order
    values = np.frombuffer(data, dtype=np.dtype(order + dtype.code))
    if len(values) != 1:
        raise UnsafePickle("a numpy scalar with more or less than one value")
    return values[0].item()  # a plain Python int, float or bool


NUMPY_STANDINS = {
    ("numpy.core.multiarray", "scalar"): _scalar_stub,
    ("numpy._core.multiarray", "scalar"): _scalar_stub,
    ("numpy.core.multiarray", "_reconstruct"): _reconstruct_stub,
    ("numpy._core.multiarray", "_reconstruct"): _reconstruct_stub,
    ("numpy", "ndarray"): _ArrayStub,
    ("numpy", "dtype"): _DTypeStub,
}


def _finish(value):
    """Swap every array stand-in in a loaded value for its numpy array."""
    if isinstance(value, _ArrayStub):
        if value.array is None:
            raise UnsafePickle("a numpy array was created but never filled in")
        return value.array
    if isinstance(value, dict):
        return {k: _finish(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finish(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_finish(v) for v in value)
    return value


class SafeUnpickler(pickle.Unpickler):
    """An unpickler that imports nothing unless it is explicitly allowed.

    allowed   a set of (module, name) pairs that may really be imported, e.g.
              {("collections", "OrderedDict")}. Default: nothing.
    standins  a dict {(module, name): object} of names answered with OUR
              object instead of an import, e.g. NUMPY_STANDINS. Default: none.
    """

    def __init__(self, file, allowed=(), standins=None):
        super().__init__(file)
        self._allowed = frozenset(allowed)
        self._standins = dict(standins or {})

    def find_class(self, module, name):
        if (module, name) in self._standins:
            return self._standins[(module, name)]
        if (module, name) in self._allowed:
            return super().find_class(module, name)
        raise UnsafePickle(f"refused to import {module}.{name}: not on the allow-list")

    def persistent_load(self, pid):
        raise UnsafePickle("refused a persistent id: this reader has no external objects")


def safe_loads(data, allowed=(), standins=None):
    """Like pickle.loads, but imports nothing outside `allowed`; names in
    `standins` get our own harmless objects (see NUMPY_STANDINS)."""
    return _finish(SafeUnpickler(io.BytesIO(data), allowed, standins).load())


def pickle_imports(data):
    """What a pickle would import & whether it calls anything, WITHOUT running it.

    Returns (imports, calls): `imports` is a sorted list of "module.name"
    strings ("?" where a name can't be read off); `calls` is the sorted list
    of object-building opcodes present. A pickle of plain data has both empty.

    STACK_GLOBAL takes its module & name from the two values on top of the
    stack. Those are followed here only as far as needed: string constants &
    strings fetched back from the memo. Anything else shows up as "?".
    """
    imports, calls = set(), set()
    recent = []   # the most recent values pushed, strings or None for "something else"
    memo = {}
    for opcode, arg, _pos in pickletools.genops(data):
        name = opcode.name
        if name in ("GLOBAL", "INST"):
            imports.add(str(arg).replace(" ", "."))
        elif name == "STACK_GLOBAL":
            pair = recent[-2:]
            ok = len(pair) == 2 and all(isinstance(v, str) for v in pair)
            imports.add(".".join(pair) if ok else "?")
            recent = recent[:-2] + [None]
        elif "UNICODE" in name or name in ("STRING", "BINSTRING", "SHORT_BINSTRING"):
            recent.append(arg)
        elif name == "MEMOIZE":
            memo[len(memo)] = recent[-1] if recent else None
        elif name in ("BINPUT", "LONG_BINPUT", "PUT"):
            memo[arg] = recent[-1] if recent else None
        elif name in ("BINGET", "LONG_BINGET", "GET"):
            recent.append(memo.get(arg))
        elif name not in ("PROTO", "FRAME"):
            recent.append(None)
        if name in _CALL_OPCODES:
            calls.add(name)
        del recent[:-4]
    return sorted(imports), sorted(calls)


def pickle_length(data):
    """The number of bytes the first pickle in `data` occupies (up to & including
    its STOP instruction), found by walking the opcodes without running them."""
    for opcode, _arg, pos in pickletools.genops(data):
        if opcode.name == "STOP":
            return pos + 1
    raise FddError("no STOP instruction: the pickle is cut off")


# iter_head_records gives up on a "record" larger than this: it is the index,
# or a hole in a download that is still being filled in.
MAX_RECORD_BYTES = 64 << 20

_DECOMPRESS = {"none": lambda b: b, "zlib": zlib.decompress}


class FddFile:
    """An .fdd file in the original key -> (start, length) layout, read-only.

        with FddFile("EMMa_v1.1.fdd") as f:
            len(f); f.keys(); f["B00ABC1234"]
            for key, value in f.items(): ...

    path         the file
    allowed      (module, name) pairs the record & index pickles may import
    standins     names answered with our own objects, e.g. NUMPY_STANDINS
    compression  "none" or "zlib", as the file was written (the file does not
                 say which; a wrong choice fails loudly on the first read)
    """

    def __init__(self, path, allowed=(), compression="none", standins=None):
        if compression not in _DECOMPRESS:
            raise FddError(f"unsupported compression '{compression}'")
        self.path = path
        self.allowed = frozenset(allowed)
        self.standins = dict(standins or {})
        self._decompress = _DECOMPRESS[compression]
        self.size = os.path.getsize(path)
        self._file = open(path, "rb")
        try:
            self.index, self.properties = self._read_index()
        except Exception:
            self._file.close()
            raise

    # -- the index at the end of the file --
    def index_bytes(self):
        """The raw (still pickled) index, for inspection with pickle_imports."""
        if self.size < 8:
            raise FddError(f"{self.path}: {self.size} bytes is too small to be an .fdd file")
        self._file.seek(-8, os.SEEK_END)
        length = int.from_bytes(self._file.read(8), "little")
        if length <= 0 or length > self.size - 8:
            raise FddError(f"{self.path}: the last 8 bytes give an index length of {length:,}, "
                           f"impossible for a {self.size:,}-byte file (cut-off download?)")
        self._file.seek(-(8 + length), os.SEEK_END)
        return self._file.read(length)

    def _read_index(self):
        index = safe_loads(self._decompress(self.index_bytes()), self.allowed, self.standins)
        if not isinstance(index, dict):
            raise FddError(f"{self.path}: the index is a {type(index).__name__}, not a dict")
        if any(isinstance(k, str) and k.startswith("_split_") for k in index):
            raise FddError(f"{self.path}: this is the newer column/split layout of the format, "
                           f"which this reader does not support")
        properties = index.pop(CUSTOM_TAG, {})
        data_end = self.size
        for key, where in index.items():
            ok = (isinstance(where, tuple) and len(where) == 2
                  and all(isinstance(v, int) and not isinstance(v, bool) for v in where)
                  and 0 <= where[0] and 0 <= where[1] and where[0] + where[1] <= data_end)
            if not ok:
                raise FddError(f"{self.path}: index entry for {key!r} is {where!r}, not a "
                               f"(start, length) pair inside the file")
        return index, properties

    # -- records --
    def raw(self, key):
        """A record's bytes as stored (still pickled)."""
        start, length = self.index[key]
        self._file.seek(start)
        return self._file.read(length)

    def __getitem__(self, key):
        return safe_loads(self._decompress(self.raw(key)), self.allowed, self.standins)

    def __len__(self):
        return len(self.index)

    def __contains__(self, key):
        return key in self.index

    def keys(self):
        return self.index.keys()

    def items(self):
        """(key, value) pairs in file order, which reads the disk front to back."""
        for key in sorted(self.index, key=lambda k: self.index[k][0]):
            yield key, self[key]

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def iter_head_records(path, allowed=(), standins=None, limit=None, stop_at=None,
                      chunk=1 << 20):
    """Records from the FRONT of a file, without its index: for a download that
    is still in progress, or a first look before trusting the index.

    Records sit back to back from byte 0, each a complete pickle, so they can
    be walked one after another. Keys live only in the index, so this yields
    (start offset, value). It stops at `limit` records, at the first cut-off
    or unreadable record (a hole in a download still being filled in), or at
    the index of a complete file.

    stop_at  only records that END at or before this byte offset are read. A
             segmented download pre-sizes the file with zeros, & a record
             that runs into the zeros can still look like a valid pickle, so
             pass the number of bytes known to have arrived from the front.
    """
    count = 0
    with open(path, "rb") as f:
        start = 0
        size = os.path.getsize(path)
        while start < size and (limit is None or count < limit):
            f.seek(start)
            data = f.read(chunk)
            try:
                length = pickle_length(data)
            except Exception:
                if len(data) < chunk or chunk >= MAX_RECORD_BYTES:
                    return           # ran off the end, or this is not a record
                chunk *= 4           # a record bigger than the window: widen it
                continue
            if stop_at is not None and start + length > stop_at:
                return
            if start + length == size - 8:
                f.seek(size - 8)
                if int.from_bytes(f.read(8), "little") == length:
                    return           # this pickle is the index of a complete file
            yield start, safe_loads(data[:length], allowed, standins)
            start += length
            count += 1
