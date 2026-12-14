"""The wrist camera publisher's MJPG passthrough (python/nodes/gripper_camera_node.py): the camera's own JPEG goes out
as it is, trimmed to its end of image, with the standard Huffman tables put in where it has none; refused where the
picture needs changing; given up for encoding where the backend decodes anyway. No device, SDK or socket is opened:
OpenCV is a stand-in that encodes with Pillow (standard tables, as libjpeg's default)."""

import importlib.util
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def jpeg(seed=0, size=(64, 48)):
    """A colour JPEG with Pillow's (standard) Huffman tables: bytes, and the picture it decodes to."""
    rng = np.random.default_rng(seed)
    out = BytesIO()
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(out, 'JPEG', quality=85)
    data = out.getvalue()
    return data, np.asarray(Image.open(BytesIO(data)).convert('RGB'))


def without_tables(data):
    """The same JPEG with its Huffman table segments taken out, as motion JPEG cameras send it."""
    out, i = bytearray(data[:2]), 2
    while data[i + 1] != 0xDA:
        end = i + 2 + int.from_bytes(data[i + 2 : i + 4], 'big')
        if data[i + 1] != 0xC4:
            out += data[i:end]
        i = end
    return bytes(out + data[i:])


class FakeCapture:
    def __init__(self, frames, *, raw_ok=True):
        self.frames, self.raw_ok, self.props = list(frames), raw_ok, {}

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.props[prop] = value
        return self.raw_ok if prop == 'CONVERT_RGB' else True

    def get(self, prop):
        return {'WIDTH': 640, 'HEIGHT': 480, 'FPS': 30.0}.get(prop, 0)

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def release(self):
        pass


@pytest.fixture
def node_module(monkeypatch):
    def imencode(ext, image, params=()):
        out = BytesIO()
        Image.fromarray(np.ascontiguousarray(image[..., ::-1])).save(out, 'JPEG', quality=85)
        return True, np.frombuffer(out.getvalue(), np.uint8)

    cv2 = SimpleNamespace(
        VideoWriter_fourcc=lambda *c: ''.join(c),
        CAP_V4L2='V4L2',
        CAP_PROP_FOURCC='FOURCC',
        CAP_PROP_FRAME_WIDTH='WIDTH',
        CAP_PROP_FRAME_HEIGHT='HEIGHT',
        CAP_PROP_FPS='FPS',
        CAP_PROP_BUFFERSIZE='BUFFERSIZE',
        CAP_PROP_CONVERT_RGB='CONVERT_RGB',
        IMWRITE_JPEG_QUALITY='QUALITY',
        imencode=imencode,
        VideoCapture=None,
    )
    monkeypatch.setitem(sys.modules, 'cv2', cv2)
    monkeypatch.syspath_prepend(str(ROOT / 'python'))
    spec = importlib.util.spec_from_file_location('gripper_camera_node_t', ROOT / 'python/nodes/gripper_camera_node.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def node(module, monkeypatch, capture, **color):
    config = {
        'camera': {
            'id': 'left_wrist',
            'fourcc': 'MJPG',
            'streams': {'color': dict({'width': 640, 'height': 480, 'fps': 30, 'passthrough_mjpg': True}, **color)},
        }
    }
    camera = module.GripperCameraNode(config) if hasattr(module, 'GripperCameraNode') else _node_class(module)(config)
    monkeypatch.setattr(camera, '_resolve_device', lambda: '/dev/video9')
    monkeypatch.setattr(module.cv2, 'VideoCapture', lambda dev, api: capture)
    camera.initialize_camera()
    return camera


def _node_class(module):
    return next(v for k, v in vars(module).items() if isinstance(v, type) and hasattr(v, 'initialize_camera'))


def test_a_camera_jpeg_goes_out_trimmed_and_with_standard_tables_where_it_has_none(node_module):
    data, picture = jpeg()
    padded = np.frombuffer(data + bytes(37), np.uint8)  # The driver's buffer runs past the end of image.
    assert node_module.mjpeg_frame(padded) == data  # Its own tables: kept as it is, only trimmed.
    bare = without_tables(data)
    assert b'\xff\xc4' not in bare[: bare.index(b'\xff\xda')]
    dht = node_module.standard_dht()
    fixed = node_module.mjpeg_frame(np.frombuffer(bare, np.uint8), dht)
    assert fixed.count(b'\xff\xc4') >= 1 and fixed.startswith(b'\xff\xd8') and fixed.endswith(b'\xff\xd9')
    assert np.array_equal(np.asarray(Image.open(BytesIO(fixed)).convert('RGB')), picture)  # Decodes to the same.
    for bad in (b'not a jpeg', data[:-2][:200]):
        with pytest.raises(ValueError):
            node_module.mjpeg_frame(np.frombuffer(bad, np.uint8), dht)
    with pytest.raises(TypeError, match='decoded the frame'):
        node_module.mjpeg_frame(np.zeros((4, 4, 3), np.uint8), dht)


def test_the_node_publishes_the_camera_jpeg_when_nothing_is_to_be_done_to_it(node_module, monkeypatch):
    data, _ = jpeg(1)
    capture = FakeCapture([])
    camera = node(node_module, monkeypatch, capture)
    assert capture.props['CONVERT_RGB'] == 0 and camera._passthrough
    raw = np.frombuffer(without_tables(data) + bytes(5), np.uint8)
    out, width, height = camera._color(raw)
    assert (width, height) == (640, 480) and out.startswith(b'\xff\xd8') and out.endswith(b'\xff\xd9')
    Image.open(BytesIO(out)).load()
    assert camera._color(np.frombuffer(b'\x00\x01garbage', np.uint8)) is None and camera._malformed == 1
    decoded = np.zeros((480, 640, 3), np.uint8)  # A backend that decodes anyway: encoded here, passthrough off.
    out, width, height = camera._color(decoded)
    assert not camera._passthrough and Image.open(BytesIO(out)).size == (640, 480)


@pytest.mark.parametrize(
    ('color', 'raw_ok', 'why'),
    [
        ({'flip': 'horizontal'}, True, 'flip'),
        ({'output_width': 320, 'output_height': 240}, True, 'downscale'),
        ({}, False, 'decodes every frame'),
        ({'passthrough_mjpg': False}, True, None),
    ],
)
def test_passthrough_is_refused_where_the_picture_needs_changing(node_module, monkeypatch, caplog, color, raw_ok, why):
    capture = FakeCapture([], raw_ok=raw_ok)
    with caplog.at_level('WARNING'):
        camera = node(node_module, monkeypatch, capture, **color)
    assert not camera._passthrough
    if why:
        assert any(why in record.getMessage() for record in caplog.records)
    if not color.get('passthrough_mjpg', True):
        assert 'CONVERT_RGB' not in capture.props
