import io
from unittest.mock import patch, Mock
from typing import Union
import numpy as np
import polars as pl
from PIL import Image
from hist2query.app.utils import load_hf_model
from hist2query.cli.serve import run

def serialize_crop(crop: Union[np.array, np.ndarray, None]=None):
    if crop is not None:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, data=np.stack(crop))
        return buffer.getvalue()
    return None

def serialize_png(crop: np.ndarray) -> bytes:
    """
    Serialize an RGB numpy array into PNG bytes.
    """
    buffer = io.BytesIO()
    image = Image.fromarray(crop.astype(np.uint8), mode="RGB")
    image.save(buffer, format="PNG")

    return buffer.getvalue()

@patch("hist2query.app.utils.create_transform")
@patch("hist2query.app.utils.timm.create_model")
def test_load_uni_model(mock_create_model, mock_create_transform):

    class MockModel:
        pretrained_cfg = {}

        def eval(self):
            return self

        def to(self, device):
            return self

    mock_create_model.return_value = MockModel()
    mock_create_transform.return_value = "mock_transform"

    model, transform, device = load_hf_model()

    assert device in ["cpu", "cuda"]
    assert transform == "mock_transform"

    mock_create_model.assert_called_once()
    mock_create_transform.assert_called_once()

def test_tcga_uni_search_post(client_no_prism2):

    payload = serialize_crop(np.random.randint(0, 255,
        size=(224, 224, 3), dtype=np.uint8))

    response = client_no_prism2.post("/search",
                data={"k": "10", "url": True, "nprobe": 1},
                files={"patch": ("patch.npz", payload,
                    "application/octet-stream")})

    assert response.status_code == 200
    response_data = response.json()
    assert 'hits' in response_data
    assert 'url' in response_data
    # results here aren't always the same length as the query because polars
    # doesn't like the negative indices generated when too few hits are found
    assert len(response_data['hits']) >= 1
    assert all('project' in elem for elem in response_data['hits'])
    assert all(slide in pl.DataFrame(response_data['hits'])['slide'].unique().to_list()
               for slide in list(response_data['url'].keys()) )

    response_no_url = client_no_prism2.post("/search",
                                            files={"patch": ("patch.npz",
            payload, "application/octet-stream")},
                                            data={"k": "50", "url": False})

    response_data = response_no_url.json()
    assert len(response_data['hits']) >= 1
    assert response_data['url'] is None

    response_no_params = client_no_prism2.post("/search",
                files={"patch": ("patch.npz", payload,
                "application/octet-stream")}, data=None)

    response_data = response_no_params.json()
    assert len(response_data['hits']) >= 1
    assert 'url' in response_data

    payload_png = serialize_png(np.random.randint(0, 255,
                size=(300, 300, 3), dtype=np.uint8))

    response_png = client_no_prism2.post("/search",
                                         files={"patch": ("patch.png",
                        payload_png, "application/octet-stream")},
                                         data={"k": "10", "url": True})

    response_data = response_png.json()
    assert len(response_data['hits']) >= 1
    assert 'url' in response_data

def test_uni2_query_no_index(client_no_index):

    payload = serialize_crop(np.random.randint(0, 255,
        size=(224, 224, 3), dtype=np.uint8))

    response = client_no_index.post("/search",
        data={"k": "10", "url": True},
        files={"patch": ("patch.npz", payload, "application/octet-stream")})

    assert response.status_code == 503

def test_prism2_chat_open_response(client_prism2):

    client, mock_virchow2 = client_prism2

    payload = serialize_crop(np.random.randint(0, 255,
        size=(224, 224, 3), dtype=np.uint8))

    response = client.post("/chat", files={"patch": ("patch.npz",
            payload, "application/octet-stream")},
            data={'question': "What type of tissue is this?"})

    assert response.status_code == 200
    assert 'response' in response.json()
    assert response.json()['response'] == 'This is cancerous breast tissue'

def test_prism2_chat_open_yes_no(client_prism2):

    client, mock_virchow2 = client_prism2
    payload = serialize_crop(np.random.randint(0, 255,
        size=(224, 224, 3), dtype=np.uint8))

    response = client.post("/chat", files={"patch": ("patch.npz",
            payload, "application/octet-stream")},
            data={'question': "Is cancer present?",
                  'binary_threshold_for_yes': '0.7'})

    assert response.status_code == 200
    assert 'response' in response.json()
    assert response.json()['response'] == ['No (P=0.6348)']

def test_prism2_chat_empty_array(client_prism2):

    client, mock_virchow2 = client_prism2
    payload = serialize_crop(np.random.randint(0, 255,
        size=(10, 10, 3), dtype=np.uint8))

    response = client.post("/chat", files={"patch": ("patch.npz",
            payload, "application/octet-stream")},
            data={'question': "Is cancer present?",
                  'binary_threshold_for_yes': '0.7'})

    assert response.status_code == 200
    assert 'response' in response.json()
    assert 'Error: no tiles computed.' in response.json()['response']
    
def test_prism2_chat_open_yes_no_cache(client_prism2):

    client, mock_virchow2 = client_prism2
    payload = serialize_crop(np.random.randint(0, 255,
        size=(224, 224, 3), dtype=np.uint8))

    response = client.post("/chat", files={"patch": ("patch.npz",
            payload, "application/octet-stream")},
            data={'question': "Is cancer present?",
                  'raw_scores_binary': True})

    assert response.status_code == 200
    assert 'response' in response.json()
    assert response.json()['response'] == [0.6348]

    response_2 = client.post("/chat", files={"patch": ("patch.npz",
                payload, "application/octet-stream")},
                data={'question': "Is cancer present?", 'raw_scores_binary': True})

    assert response_2.status_code == 200
    assert 'response' in response_2.json()
    assert response_2.json()['response'] == [0.6348]

    assert mock_virchow2.call_count == 1

def test_prism2_chat_no_cuda(client_no_prism2):

    payload = serialize_crop(np.random.randint(0, 255,
        size=(224, 224, 3), dtype=np.uint8))

    response = client_no_prism2.post("/chat",
            files={"patch": ("patch.npz",
            payload, "application/octet-stream")},
            data={'question': "What type of tissue is this?"})

    assert response.status_code == 503

@patch("hist2query.cli.serve.uvicorn.run")
@patch("hist2query.cli.serve.create_app")
def test_app_cli(mock_app, mock_uvicorn):
    args = Mock()

    args.model = "fake-model"
    args.index = "fake.index"
    args.metadata = "fake.parquet"
    args.host = "127.0.0.1"
    args.port = 8000
    args.workers = 1

    fake_app = Mock()
    mock_app.return_value = fake_app

    run(args)

    mock_app.assert_called_once()
    mock_uvicorn.assert_called_once_with(
        fake_app,
        host="127.0.0.1",
        port=8000,
        workers=1)