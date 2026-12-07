import base64
import hashlib
import os
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from app.execution.operations import ClassificationTask
from app.inference.classifier import classify
from app.inference.registry import RESNET18

from .test_discovery import request, run_node
from .test_jobs import JOB_SETTINGS, submit, wait_job
from .test_network import add_peer, wait_for_state
from .test_tasks import finish


def encode(image, image_format="PNG", **options):
    data = BytesIO()
    image.save(data, format=image_format, **options)
    return base64.b64encode(data.getvalue()).decode()


def fixtures():
    images = []
    for index in range(8):
        image = Image.new("RGB", (96, 72), (20 + 17 * index, 85, 190 - 11 * index))
        draw = ImageDraw.Draw(image)
        draw.ellipse((4 + index, 9, 60 + index, 56), fill=(225, 34 + 7 * index, 51))
        draw.line((4, 60 - index, 90, 64), fill=(20, 200, 200), width=index + 1)
        images.append(encode(image))
    return images


@pytest.fixture
def model_directory():
    path = os.getenv("COMPUTESHARE_TEST_MODEL_DIR")
    if not path:
        pytest.skip("requires an explicitly supplied pretrained model cache")
    return Path(path).resolve()


def task(images, **options):
    return {"kind": "image_classification", "images_base64": images, "top_k": 3, **options}


def run_task(port, payload):
    state = request(port, "tasks", method="POST", payload=payload)
    return finish(port, state["task_id"])


def assert_predictions(images, result, provider="CPUExecutionProvider"):
    assert result["model_id"] == RESNET18.model_id
    assert result["model_version"] == RESNET18.version
    assert result["model_sha256"] == RESNET18.weights.sha256
    assert result["labels_sha256"] == RESNET18.labels.sha256
    assert result["provider"] == provider
    assert len(result["predictions"]) == len(images)
    for image, prediction in zip(images, result["predictions"], strict=True):
        assert prediction["image_sha256"] == hashlib.sha256(base64.b64decode(image)).hexdigest()
        assert len(prediction["classes"]) == 3
        scores = [entry["probability"] for entry in prediction["classes"]]
        assert scores == sorted(scores, reverse=True)
        assert all(0 <= score <= 1 for score in scores)


def test_missing_and_corrupted_model_caches_fail_explicitly(tmp_path):
    image = fixtures()[0]
    cache = tmp_path / "model-cache"
    with run_node(
        tmp_path, "uncached", settings=JOB_SETTINGS | {"COMPUTESHARE_MODEL_DIR": str(cache)},
    ) as (port, _):
        assert request(port, "models")[0]["cache_status"] == "model_missing"
        missing = run_task(port, task([image]))
        assert (missing["status"], missing["error"]) == ("failed", "model_missing")
        cache.mkdir()
        (cache / RESNET18.weights.name).write_bytes(b"corrupt")
        assert request(port, "models")[0]["cache_status"] == "model_checksum_mismatch"
        corrupt = run_task(port, task([image]))
        assert (corrupt["status"], corrupt["error"]) == ("failed", "model_checksum_mismatch")


def test_cpu_inference_single_image_and_invalid_inputs(tmp_path, model_directory):
    images = fixtures()
    photo = os.getenv("COMPUTESHARE_TEST_SAMPLE_IMAGE")
    if photo:
        with Image.open(photo) as sample:
            sample.thumbnail((256, 256))
            images[0] = encode(sample, "JPEG", quality=80)
    settings = JOB_SETTINGS | {"COMPUTESHARE_MODEL_DIR": str(model_directory)}
    with run_node(tmp_path, "cpu", settings=settings) as (port, _):
        assert request(port, "models")[0]["cache_status"] == "verified"
        single = run_task(port, task(images[:1]))
        assert single["status"] == "completed", single
        result = request(port, f"tasks/{single['task_id']}/result")
        assert_predictions(images[:1], result)
        if photo:
            assert result["predictions"][0]["classes"][0]["synset"] == "n02111889"
        invalid = run_task(port, task([base64.b64encode(b"not an image").decode()]))
        assert (invalid["status"], invalid["error"]) == ("failed", "invalid_image")
        mismatch = run_task(port, task(images[:1], model_version="v9"))
        assert (mismatch["status"], mismatch["error"]) == ("failed", "model_version_unsupported")


def test_local_and_distributed_inference_match(tmp_path, model_directory):
    unique = fixtures()
    settings = JOB_SETTINGS | {"COMPUTESHARE_MODEL_DIR": str(model_directory)}
    large_test = os.getenv("COMPUTESHARE_TEST_CLASSIFICATION_1000") == "1"

    def classify_job(port, count, mode):
        images = [unique[index % len(unique)] for index in range(count)]
        tasks = [task(images[start:start + 16]) for start in range(0, count, 16)]
        job_id = submit(port, tasks, mode=mode)
        detail = wait_job(port, job_id)
        assert detail["status"] == "completed", detail
        aggregate = request(port, f"jobs/{job_id}/result")
        assert aggregate["integrity"] == "verified"
        assert len(aggregate["results"]) == len(tasks)
        predictions = []
        for submitted, entry in zip(tasks, aggregate["results"], strict=True):
            assert_predictions(submitted["images_base64"], entry["result"])
            predictions.extend(entry["result"]["predictions"])
        assert len(predictions) == count
        return detail, predictions

    with (
        run_node(tmp_path, "coordinator", settings=settings) as (port, coordinator_id),
        run_node(tmp_path, "peer-a", settings=settings) as (a, a_id),
        run_node(tmp_path, "peer-b", settings=settings) as (b, b_id),
    ):
        add_peer(port, a)
        add_peer(port, b)
        wait_for_state(port, a_id, "AVAILABLE")
        wait_for_state(port, b_id, "AVAILABLE")
        _, reference = classify_job(port, 100 if large_test else 24, "local")
        distributed_job, predictions = classify_job(port, 1000 if large_test else 48, "cluster")
        assert {entry["worker_id"] for entry in distributed_job["tasks"]} == {coordinator_id, a_id, b_id}
        for index, prediction in enumerate(predictions):
            expected = reference[index % len(unique)]
            assert prediction["image_sha256"] == expected["image_sha256"]
            assert [item["class_index"] for item in prediction["classes"]] == [
                item["class_index"] for item in expected["classes"]
            ]
            assert [item["probability"] for item in prediction["classes"]] == pytest.approx(
                [item["probability"] for item in expected["classes"]], rel=5e-4, abs=1e-6,
            )


def test_gpu_inference_matches_cpu_when_requested(tmp_path, model_directory):
    device = os.getenv("COMPUTESHARE_TEST_GPU_DEVICE")
    if device not in ("cuda", "dml"):
        pytest.skip("requires an explicitly selected GPU runtime")
    settings = JOB_SETTINGS | {
        "COMPUTESHARE_MODEL_DIR": str(model_directory),
        "COMPUTESHARE_INFERENCE_DEVICE": device,
    }
    images = fixtures()[:3]
    spec = task(images)
    reference = classify(ClassificationTask.model_validate(spec), model_directory, "cpu")
    with (
        run_node(tmp_path, "gpu", settings=settings) as (port, _),
        run_node(
            tmp_path, "cpu-peer", settings=settings | {"COMPUTESHARE_INFERENCE_DEVICE": "cpu"},
        ) as (peer, peer_id),
    ):
        state = run_task(port, spec)
        assert state["status"] == "completed", state
        result = request(port, f"tasks/{state['task_id']}/result")
        provider = "DmlExecutionProvider" if device == "dml" else "CUDAExecutionProvider"
        assert_predictions(images, result, provider)
        for actual, expected in zip(result["predictions"], reference.predictions, strict=True):
            assert [entry["class_index"] for entry in actual["classes"]] == [
                entry.class_index for entry in expected.classes
            ]
            assert [entry["probability"] for entry in actual["classes"]] == pytest.approx(
                [entry.probability for entry in expected.classes], abs=2e-4, rel=1e-2,
            )
        add_peer(port, peer)
        wait_for_state(port, peer_id, "AVAILABLE")
        mixed = submit(port, [spec, spec], mode="cluster")
        detail = wait_job(port, mixed)
        assert detail["status"] == "completed", detail
        outputs = request(port, f"jobs/{mixed}/result")["results"]
        assert_predictions(images, outputs[0]["result"], provider)
        assert_predictions(images, outputs[1]["result"], "CPUExecutionProvider")
        for gpu, cpu in zip(outputs[0]["result"]["predictions"], outputs[1]["result"]["predictions"], strict=True):
            assert [entry["class_index"] for entry in gpu["classes"]] == [
                entry["class_index"] for entry in cpu["classes"]
            ]
            assert [entry["probability"] for entry in gpu["classes"]] == pytest.approx(
                [entry["probability"] for entry in cpu["classes"]], abs=2e-4, rel=1e-2,
            )
