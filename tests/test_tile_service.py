"""XYZ tile services through GDAL's WMS driver, served locally.

A small HTTP server in this process renders Web Mercator tiles whose
pixels encode their own longitude and latitude (R and G), so any read,
native or warped, can be checked pixel by pixel against PROJ. The
server also logs every request, so the tests can say exactly which
tiles a read touched.
"""

from __future__ import annotations

import math
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
import xarray as xr
from osgeo import gdal

import gdalxarray

pyproj = pytest.importorskip("pyproj")

R_EARTH = 6378137.0
HALF = math.pi * R_EARTH
STEP = 2000  # encoding: floor(degrees * STEP) mod 256


def _tile_png(z, x, y):
    size = 2 * HALF / 2**z
    i = (np.arange(256) + 0.5) / 256
    lon = np.degrees((-HALF + (x + i) * size) / R_EARTH)
    lat = np.degrees(2 * np.arctan(np.exp((HALF - (y + i) * size) / R_EARTH)) - math.pi / 2)
    mem = gdal.GetDriverByName("MEM").Create("", 256, 256, 3, gdal.GDT_Byte)
    mem.GetRasterBand(1).WriteArray(
        np.broadcast_to(np.floor(lon * STEP) % 256, (256, 256)).astype("uint8")
    )
    mem.GetRasterBand(2).WriteArray(
        np.broadcast_to((np.floor(lat * STEP) % 256)[:, None], (256, 256)).astype("uint8")
    )
    mem.GetRasterBand(3).Fill(255)
    name = f"/vsimem/tile_{uuid.uuid4().hex}.png"
    gdal.GetDriverByName("PNG").CreateCopy(name, mem)
    f = gdal.VSIFOpenL(name, "rb")
    data = gdal.VSIFReadL(1, gdal.VSIStatL(name).size, f)
    gdal.VSIFCloseL(f)
    gdal.Unlink(name)
    return bytes(data)


class _Server:
    def __init__(self):
        self.log = []
        lock = threading.Lock()
        log = self.log

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                try:
                    z, x, y = (int(v) for v in self.path.strip("/").split(".")[0].split("/"))
                except ValueError:
                    self.send_response(404)
                    self.end_headers()
                    return
                with lock:
                    log.append((z, x, y))
                body = _tile_png(z, x, y)
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def xyz(self, level=18, cache=None):
        extra = f"<Cache><Path>{cache}</Path></Cache>" if cache else ""
        return f"""<GDAL_WMS>
  <Service name="TMS"><ServerUrl>{self.url}/${{z}}/${{x}}/${{y}}.png</ServerUrl></Service>
  <DataWindow>
    <UpperLeftX>-20037508.34</UpperLeftX><UpperLeftY>20037508.34</UpperLeftY>
    <LowerRightX>20037508.34</LowerRightX><LowerRightY>-20037508.34</LowerRightY>
    <TileLevel>{level}</TileLevel><TileCountX>1</TileCountX><TileCountY>1</TileCountY>
    <YOrigin>top</YOrigin>
  </DataWindow>
  <Projection>EPSG:3857</Projection>
  <BlockSizeX>256</BlockSizeX><BlockSizeY>256</BlockSizeY>
  <BandsCount>3</BandsCount>{extra}
</GDAL_WMS>"""


@pytest.fixture(scope="module")
def server():
    s = _Server()
    yield s
    s.httpd.shutdown()


def _georef_ok(da, crs, tol=1):
    """Fraction of pixels whose encoded lon/lat match their coordinates."""
    xx, yy = np.meshgrid(da.x.values, da.y.values)
    lon, lat = pyproj.Transformer.from_crs(crs, 4326, always_xy=True).transform(xx, yy)
    rgb = da.values.astype(int)
    out = np.ones(lon.shape, bool)
    for band, deg in ((0, lon), (1, lat)):
        expect = (np.floor(deg * STEP) % 256).astype(int)
        d = np.minimum((rgb[band] - expect) % 256, (expect - rgb[band]) % 256)
        out &= d <= tol
    return float(out.mean())


def _to(crs, lon, lat):
    return pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)


def test_native_world_opens_lazily(server):
    server.log.clear()
    da = xr.open_dataset(server.xyz(), engine="gdalxarray", multidim=False)["band_data"]
    assert da.shape == (3, 2**26, 2**26)
    assert server.log == []
    x0, y0 = _to(3857, -0.005, 51.495)
    x1, y1 = _to(3857, 0.005, 51.505)
    win = da.sel(x=slice(x0, x1), y=slice(y1, y0)).compute()
    assert {z for z, _, _ in server.log} == {18}
    assert _georef_ok(win, 3857) == 1.0


def test_warp_to_british_national_grid(server):
    x0, y0 = _to(27700, -0.005, 51.495)
    x1, y1 = _to(27700, 0.005, 51.505)
    bbox = (round(x0), round(y0), round(x1), round(y1))
    server.log.clear()
    rec = gdalxarray.warp(server.xyz(), crs="EPSG:27700", bbox=bbox, resolution=2)
    da = xr.open_dataset(rec, engine="gdalxarray", multidim=False)["band_data"].compute()
    assert float(da.x[0]) == bbox[0] + 1 and float(da.y[0]) == bbox[3] - 1
    assert _georef_ok(da, 27700) == 1.0
    assert len(server.log) < 20  # a few tiles, not the tile union of a big box


def test_resolution_picks_the_zoom(server):
    server.log.clear()
    rec = gdalxarray.warp(
        server.xyz(), crs="EPSG:27700", bbox=(500000, 150000, 560000, 200000), resolution=100
    )
    da = xr.open_dataset(rec, engine="gdalxarray", multidim=False)["band_data"].compute()
    zooms = {z for z, _, _ in server.log}
    assert len(zooms) == 1 and zooms.pop() < 13
    assert _georef_ok(da, 27700, tol=3) == 1.0


@pytest.mark.parametrize(
    "lon,lat,epsg",
    [(147.33, -42.88, 32755), (10.75, 59.91, 32632), (-78.47, -0.18, 32717)],
)
def test_chips_on_local_utm(server, lon, lat, epsg):
    cx, cy = (round(v / 10) * 10 for v in _to(epsg, lon, lat))
    rec = gdalxarray.warp(
        server.xyz(),
        crs=f"EPSG:{epsg}",
        bbox=(cx - 640, cy - 640, cx + 640, cy + 640),
        resolution=10,
    )
    da = xr.open_dataset(rec, engine="gdalxarray", multidim=False)["band_data"].compute()
    assert da.shape == (3, 128, 128)
    assert _georef_ok(da, epsg, tol=2) == 1.0


def test_cache_serves_the_second_read(server, tmp_path):
    rec = gdalxarray.warp(
        server.xyz(cache=tmp_path),
        crs="EPSG:27700",
        bbox=(528000, 176000, 530000, 178000),
        resolution=2,
    )
    server.log.clear()
    xr.open_dataset(rec, engine="gdalxarray", multidim=False)["band_data"].compute()
    assert server.log
    server.log.clear()
    xr.open_dataset(rec, engine="gdalxarray", multidim=False)["band_data"].compute()
    assert server.log == []
