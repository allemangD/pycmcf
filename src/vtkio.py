"""Writes triangle meshes with per-point arrays as binary legacy VTK."""
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkIOLegacy import vtkPolyDataWriter


def write_vtk(path: Path, V, F, arrays=None):
    """Points V (n, 3), triangles F (m, 3) and per-point arrays {name: (n,) or (n, k)}."""
    points = vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(V, dtype=np.float64), deep=True))
    cells = vtkCellArray()
    cells.SetData(
        numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(F) + 1, 3, dtype=np.int64), deep=True),
        numpy_to_vtkIdTypeArray(np.ascontiguousarray(F, dtype=np.int64).ravel(), deep=True),
    )
    pd = vtkPolyData()
    pd.SetPoints(points)
    pd.SetPolys(cells)
    for name, a in (arrays or {}).items():
        arr = numpy_to_vtk(np.ascontiguousarray(a, dtype=np.float64), deep=True)
        arr.SetName(name)
        pd.GetPointData().AddArray(arr)
    pipe = vtkPolyDataWriter()
    pipe.file_name = str(path)
    pipe.SetFileTypeToBinary()
    pipe.input_data = pd
    pipe.Update()
