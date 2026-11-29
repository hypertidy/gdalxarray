"""Engine auto-discovery: gdalxarray claims only GDAL-specific forms.

xarray asks each installed engine in turn whether it can open a source
when ``engine=`` is not given, and gdalxarray is asked before the zarr,
kerchunk and rasterio engines. It therefore claims nothing another engine
could be meant to open.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from xarray.backends import plugins

from gdalxarray import GDALBackendEntrypoint
from gdalxarray.backend import _is_gdal_specific_dsn


@pytest.fixture
def backend():
    return GDALBackendEntrypoint()


@pytest.mark.parametrize(
    "dsn",
    [
        "/vsicurl/https://example.com/a.tif",
        "/vsis3/bucket/store.zarr",
        "/vsizip//data/a.zip/a.nc",
        "vrt://a.tif?bands=1",
        'ZARR:"/data/store.zarr"',
        'NETCDF:"/data/a.nc":sst',
        "NETCDF:/data/a.nc:sst",
        "HDF4_EOS:EOS_GRID:a.hdf:grid:field",
    ],
)
def test_gdal_specific_forms(dsn):
    assert _is_gdal_specific_dsn(dsn)


@pytest.mark.parametrize(
    "dsn",
    [
        "a.nc",
        "/data/store.zarr",
        "./image.tif",
        "~/image.tif",
        "C:\\data\\image.tif",
        "C:/data/image.tif",
        "https://example.com/store.zarr",
        "s3://bucket/store.zarr",
        "file:///data/a.nc",
        "simplecache::https://example.com/a.nc",
        "reference://",
        "",
        None,
        b"CDF\x01",
    ],
)
def test_ordinary_paths_and_urls_are_not_gdal_specific(dsn):
    assert not _is_gdal_specific_dsn(dsn)


@pytest.fixture(scope="module")
def gdal_zarr(tmp_path_factory, synthetic_geotiff) -> str:
    """A Zarr store written by GDAL from the synthetic GeoTIFF."""
    from osgeo import gdal

    path = str(tmp_path_factory.mktemp("zarr") / "synthetic.zarr")
    gdal.Translate(path, synthetic_geotiff, format="Zarr")
    return path


def test_plain_paths_never_claimed(backend, synthetic_geotiff, gdal_zarr, tmp_path):
    """Files GDAL opens perfectly well are still left to other engines."""
    assert isinstance(backend.open_dataset(gdal_zarr), xr.Dataset)
    assert not backend.guess_can_open(gdal_zarr)
    assert not backend.guess_can_open(synthetic_geotiff)
    assert not backend.guess_can_open(str(tmp_path / "missing.nc"))
    assert not backend.guess_can_open(tmp_path / "missing.nc")


def test_gdal_form_claimed_when_the_default_open_reads_it(backend, gdal_zarr):
    dsn = f'ZARR:"{gdal_zarr}"'
    assert backend.guess_can_open(dsn)
    assert plugins.guess_engine(dsn) == "gdalxarray"
    assert isinstance(xr.open_dataset(dsn), xr.Dataset)


def test_gdal_form_not_claimed_when_the_default_open_cannot_read_it(backend, synthetic_geotiff):
    """A classic-only source needs multidim=False, so it is not claimed."""
    dsn = f"vrt://{synthetic_geotiff}?bands=1"
    assert not backend.guess_can_open(dsn)
    assert not backend.guess_can_open("/vsimem/gdalxarray-no-such-file.zarr")
    # ... and opening it by name says what to pass.
    with pytest.raises(ValueError, match="multidim=False"):
        backend.open_dataset(dsn)
    assert isinstance(backend.open_dataset(dsn, multidim=False), xr.Dataset)


def test_local_zarr_store_goes_to_the_zarr_engine(tmp_path):
    pytest.importorskip("zarr")
    path = str(tmp_path / "x.zarr")
    xr.Dataset({"v": (("y", "x"), np.arange(12.0).reshape(3, 4))}).to_zarr(path)
    assert plugins.guess_engine(path) == "zarr"


def test_geotiff_is_not_taken_by_gdalxarray(synthetic_geotiff):
    try:
        engine = plugins.guess_engine(synthetic_geotiff)
    except ValueError:
        return  # no installed engine claims it: xarray says so itself
    assert engine != "gdalxarray"
