"""Minimal readers for triangle meshes: OBJ, PLY, STL & GLB (tracker item B23).

A mesh is a surface made of triangles: a list of corner points ("vertices")
& a list of triangles ("faces"), each naming three vertices by index. Every
reader here returns exactly that:

    vertices  [n, 3] float64, in whatever units the file uses
    faces     [m, 3] int64, indices into vertices

Colours, textures, normals & materials are ignored: mass properties need the
shape only. Faces with more than three corners are split into triangles.

Written by hand, with numpy & the standard library only, so the project gains
no dependency. Each reader supports the common flavour of its format & raises
`MeshError` on anything else, so an unsupported file is noticed, not misread.
"""

import json
import os
import struct

import numpy as np


class MeshError(ValueError):
    """A mesh file could not be read. The message says which file & why."""


def _fan(corners):
    """Split one polygon (a list of vertex indices) into triangles.

    A "fan": every triangle shares the polygon's first corner. Exact for
    convex polygons, which is what mesh files contain in practice.
    """
    return [(corners[0], corners[i], corners[i + 1]) for i in range(1, len(corners) - 1)]


def read_obj(path):
    """Wavefront OBJ: text lines "v x y z" (a vertex) & "f a b c ..." (a face).

    Face entries may look like "7", "7/2" or "7/2/5" (vertex / texture /
    normal); only the first number is used. Indices start at 1, & negative
    ones count back from the last vertex read so far.
    """
    vertices, faces = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                vertices.append(line.split()[1:4])
            elif line.startswith("f "):
                corners = []
                for token in line.split()[1:]:
                    i = int(token.split("/")[0])
                    corners.append(i - 1 if i > 0 else len(vertices) + i)
                faces.extend(_fan(corners))
    return _finish(path, np.array(vertices, dtype=np.float64).reshape(-1, 3), faces)


_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
              "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
              "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
              "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def read_ply(path):
    """Stanford PLY, text ("ascii") or binary little-endian.

    The file starts with a text header that lists its "elements" (vertex,
    face) & each element's columns, then the numbers. Vertices must have
    x, y, z columns; faces a list column of vertex indices.
    """
    with open(path, "rb") as f:
        raw = f.read()
    end = raw.find(b"end_header")
    if not raw.startswith(b"ply") or end < 0:
        raise MeshError(f"{path}: not a PLY file")
    body_start = raw.index(b"\n", end) + 1
    fmt, elements = None, []   # elements: [name, count, [(column, type or (count type, item type))]]
    for line in raw[:end].decode("ascii", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            elements.append([parts[1], int(parts[2]), []])
        elif parts[0] == "property":
            if parts[1] == "list":
                elements[-1][2].append((parts[4], (_PLY_TYPES[parts[2]], _PLY_TYPES[parts[3]])))
            else:
                elements[-1][2].append((parts[2], _PLY_TYPES[parts[1]]))
    if fmt not in ("ascii", "binary_little_endian"):
        raise MeshError(f"{path}: unsupported PLY format {fmt!r}")

    vertices, faces = None, []
    if fmt == "ascii":
        lines = raw[body_start:].decode("ascii", errors="replace").split("\n")
        row = 0
        for name, count, columns in elements:
            block = lines[row:row + count]
            row += count
            if name == "vertex":
                names = [c for c, _ in columns]
                table = np.array([b.split() for b in block], dtype=np.float64)
                vertices = table[:, [names.index(a) for a in "xyz"]]
            elif name == "face":
                for b in block:
                    numbers = [int(v) for v in b.split()]
                    faces.extend(_fan(numbers[1:1 + numbers[0]]))
    else:
        pos = body_start
        for name, count, columns in elements:
            has_list = any(isinstance(t, tuple) for _, t in columns)
            if not has_list:
                dtype = np.dtype([(c, "<" + t) for c, t in columns])
                table = np.frombuffer(raw, dtype=dtype, count=count, offset=pos)
                pos += dtype.itemsize * count
                if name == "vertex":
                    vertices = np.stack([table[a] for a in "xyz"], axis=1).astype(np.float64)
                continue
            if name != "face":
                raise MeshError(f"{path}: list column in element {name!r} is not supported")
            pos, faces = _ply_binary_faces(path, raw, pos, count, columns)
    if vertices is None:
        raise MeshError(f"{path}: PLY has no vertex element")
    return _finish(path, vertices, faces)


def _ply_binary_faces(path, raw, pos, count, columns):
    """Read `count` binary face rows starting at byte `pos`."""
    if len(columns) == 1:
        count_type, item_type = columns[0][1]
        # Fast path, by far the usual case: every face is a triangle, so the
        # rows all have the same length & numpy can read them in one go.
        row = np.dtype([("n", "<" + count_type), ("v", "<" + item_type, 3)])
        if pos + row.itemsize * count <= len(raw):
            table = np.frombuffer(raw, dtype=row, count=count, offset=pos)
            if np.all(table["n"] == 3):
                return pos + row.itemsize * count, [tuple(v) for v in table["v"].tolist()]
    faces = []
    for _ in range(count):  # general path: polygons of any size, extra columns
        for _, kind in columns:
            if isinstance(kind, tuple):
                n = int(np.frombuffer(raw, "<" + kind[0], 1, pos)[0])
                pos += np.dtype(kind[0]).itemsize
                corners = np.frombuffer(raw, "<" + kind[1], n, pos).tolist()
                pos += np.dtype(kind[1]).itemsize * n
                faces.extend(_fan(corners))
            else:
                pos += np.dtype(kind).itemsize
    return pos, faces


def read_stl(path):
    """STL, binary or text. STL stores every triangle's three corners in full,
    with no shared vertices; `weld` in mass_properties.py joins them up again.
    """
    with open(path, "rb") as f:
        raw = f.read()
    # A binary STL is an 80-byte header, a triangle count, then 50 bytes per
    # triangle. If the size fits that exactly, it is binary (a text STL can
    # also start with "solid", so the size is the reliable test).
    if len(raw) >= 84:
        count = struct.unpack("<I", raw[80:84])[0]
        if len(raw) == 84 + 50 * count:
            row = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")])
            corners = np.frombuffer(raw, dtype=row, count=count, offset=84)["corners"]
            vertices = corners.reshape(-1, 3).astype(np.float64)
            return _finish(path, vertices, np.arange(len(vertices)).reshape(-1, 3))
    vertices = [line.split()[1:4] for line in raw.decode("ascii", errors="replace").splitlines()
                if line.strip().startswith("vertex")]
    if not vertices or len(vertices) % 3:
        raise MeshError(f"{path}: not a readable STL file")
    vertices = np.array(vertices, dtype=np.float64)
    return _finish(path, vertices, np.arange(len(vertices)).reshape(-1, 3))


_GLB_COMPONENT = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_GLB_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path):
    """Binary glTF (.glb): a JSON description followed by one block of numbers.

    The JSON lists "nodes" arranged in a tree, each with an optional mesh & a
    placement (a 4x4 matrix, or translation / rotation / scale). Every mesh
    part is read, moved by its node's placement, & all parts are joined into
    one mesh. Compressed meshes (Draco, meshopt) are not supported.

    The points come back in the file's own axes, where y is up; `read_mesh`
    turns them.
    """
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:4] != b"glTF":
        raise MeshError(f"{path}: not a GLB file")
    json_len = struct.unpack("<I", raw[12:16])[0]
    doc = json.loads(raw[20:20 + json_len])
    if doc.get("extensionsRequired"):
        raise MeshError(f"{path}: needs unsupported glTF extensions "
                        f"{doc['extensionsRequired']}")
    blob = raw[20 + json_len + 8:]  # the binary chunk, after its own 8-byte header

    def accessor(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        width = _GLB_WIDTH[a["type"]]
        dtype = np.dtype(_GLB_COMPONENT[a["componentType"]])
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = view.get("byteStride") or dtype.itemsize * width
        if stride == dtype.itemsize * width:
            flat = np.frombuffer(blob, dtype, a["count"] * width, start)
        else:  # numbers interleaved with other data: pick each row out
            flat = np.concatenate([np.frombuffer(blob, dtype, width, start + i * stride)
                                   for i in range(a["count"])])
        return flat.reshape(a["count"], width)

    def placement(node):
        if "matrix" in node:
            return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T  # stored by column
        m = np.eye(4)
        x, y, z, w = node.get("rotation", [0, 0, 0, 1])
        m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        m[:3, :3] *= np.array(node.get("scale", [1, 1, 1]))
        m[:3, 3] = node.get("translation", [0, 0, 0])
        return m

    all_vertices, all_faces, offset = [], [], 0

    def visit(index, parent):
        nonlocal offset
        node = doc["nodes"][index]
        world = parent @ placement(node)
        if "mesh" in node:
            for part in doc["meshes"][node["mesh"]]["primitives"]:
                if part.get("mode", 4) != 4:  # 4 = triangles
                    continue
                points = accessor(part["attributes"]["POSITION"]).astype(np.float64)
                points = points @ world[:3, :3].T + world[:3, 3]
                if "indices" in part:
                    triangles = accessor(part["indices"]).astype(np.int64).reshape(-1, 3)
                else:
                    triangles = np.arange(len(points)).reshape(-1, 3)
                all_vertices.append(points)
                all_faces.append(triangles + offset)
                offset += len(points)
        for child in node.get("children", []):
            visit(child, world)

    scene = doc["scenes"][doc.get("scene", 0)]
    for root in scene["nodes"]:
        visit(root, np.eye(4))
    if not all_vertices:
        raise MeshError(f"{path}: GLB holds no triangle mesh")
    return _finish(path, np.concatenate(all_vertices), np.concatenate(all_faces))


def _finish(path, vertices, faces):
    """Common checks, & the promised array types."""
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(vertices) == 0 or len(faces) == 0:
        raise MeshError(f"{path}: no vertices or no faces found")
    if not np.isfinite(vertices).all():
        raise MeshError(f"{path}: a vertex is not a finite number")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise MeshError(f"{path}: a face names a vertex that does not exist")
    return vertices, faces


_READERS = {".obj": read_obj, ".ply": read_ply, ".stl": read_stl, ".glb": read_glb}


# The project's meshes have z up. The glTF standard says y is up in every .glb;
# the other formats do not say, & are taken to be z-up already.
_FORMAT_UP = {".glb": "y"}
# For each upward axis, a rotation (never a mirror image) that brings it to z.
_TO_Z_UP = {
    "x": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]),   # (x, y, z) -> (y, z, x)
    "y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),  # (x, y, z) -> (x, -z, y)
}


def read_mesh(path, up=None):
    """Read a mesh file, choosing the reader by the file's extension.

    up  which of the FILE's axes points up: "x", "y" or "z". None (default)
        means the format's convention: "y" for .glb, "z" for the rest. The
        mesh is turned so that this axis becomes z. "z" leaves the numbers as
        they are in the file.

    Returns (vertices [n, 3] float64, faces [m, 3] int64), with z up.
    """
    if up not in (None, "x", "y", "z"):
        raise MeshError(f"up must be 'x', 'y', 'z' or None, got {up!r}")
    ext = os.path.splitext(str(path))[1].lower()
    if ext not in _READERS:
        raise MeshError(f"{path}: unsupported mesh type {ext!r}; "
                        f"supported: {', '.join(sorted(_READERS))}")
    vertices, faces = _READERS[ext](str(path))
    up = up or _FORMAT_UP.get(ext, "z")
    return (vertices if up == "z" else vertices @ _TO_Z_UP[up].T), faces
