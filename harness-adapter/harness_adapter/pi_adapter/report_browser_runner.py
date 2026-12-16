"""Open freshly generated Eval HTML in the project sandbox's Chromium."""

# pyright: reportMissingImports=false

import hashlib
import json
import mimetypes
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

from playwright.sync_api import expect, sync_playwright


ORIGIN = "https://eval-report.invalid"
IMAGE_TYPES = ("image", "image_url", "input_image")
ASSET_BRIDGE = """
const frame = document.querySelector("iframe");
window.addEventListener("message", async event => {
  const request = event.data;
  if (event.source !== frame.contentWindow ||
      request?.type !== "pyromind-asset-request") return;
  const response = { type: "pyromind-asset-response", id: request.id };
  try {
    const asset = await fetch("/asset?path=" + encodeURIComponent(request.path));
    if (!asset.ok) throw Error("Asset unavailable");
    response.mime = asset.headers.get("content-type");
    response.buffer = await asset.arrayBuffer();
    frame.contentWindow.postMessage(response, "*", [response.buffer]);
  } catch {
    frame.contentWindow.postMessage({ ...response, error: "Asset unavailable" }, "*");
  }
});
frame.srcdoc = DOCUMENT;
"""


def javascript(value):
    return json.dumps(value, ensure_ascii=False).replace("<", r"\u003c")


@contextmanager
def report_browser():
    with (
        TemporaryDirectory(prefix="echomind-chromium-") as temporary,
        sync_playwright() as p,
    ):
        root = Path(temporary)
        environment = dict(os.environ)
        for key, directory in (
            ("XDG_CONFIG_HOME", "config"),
            ("XDG_CACHE_HOME", "cache"),
        ):
            path = root / directory
            path.mkdir()
            environment[key] = str(path)
        fallback_fonts = Path("/opt/pyromind/eval-report-fonts/fonts.conf")
        if (
            "FONTCONFIG_FILE" not in environment
            and not Path("/etc/fonts/fonts.conf").is_file()
            and fallback_fonts.is_file()
        ):
            environment["FONTCONFIG_FILE"] = str(fallback_fonts)
        chromium = environment.get("PYROMIND_REPORT_CHROMIUM")
        with p.chromium.launch(
            headless=True,
            executable_path=chromium,
            env=environment,
            timeout=15000,
        ) as browser:
            yield browser


def validate(directory: Path) -> dict:
    spec = json.loads((directory / "input.json").read_text())
    count = len(spec["records"])
    storage = Path(spec["storage_root"]).resolve() if count else None
    documents = {}
    digests = {}
    for name, checksum in spec["sha256"].items():
        content = (directory / f"{name}.html").read_bytes()
        if hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError("HTML changed before sandbox validation")
        documents[name] = content.decode()
        digests[name] = checksum

    hosted_assets = {}
    hosted_asset_paths = spec.get("hosted_asset_paths", {})
    for key, target in spec["storage_assets"].items():
        record, separator, asset = key.rpartition(":")
        parent = PurePosixPath(record).parent
        default = str(parent / asset) if separator else key
        hosted_assets[hosted_asset_paths.get(key, default)] = target

    def serve_asset(route, name):
        if storage is not None:
            media = (storage / name).resolve()
            if media.is_relative_to(storage) and media.is_file():
                kind = mimetypes.guess_type(media.name)[0] or "application/octet-stream"
                route.fulfill(path=media, content_type=kind)
                return
        route.fulfill(status=404)

    def serve(route):
        url = urlsplit(route.request.url)
        if f"{url.scheme}://{url.netloc}" != ORIGIN:
            route.abort()
        elif url.path == "/hosted.html":
            route.fulfill(
                body=documents["hosted"], content_type="text/html; charset=utf-8"
            )
        elif url.path == "/cloud.html":
            injection = (
                "<script>window.__PYROMIND_EVALUATION__="
                + javascript({"atifs": spec["records"] or [{"atif": {"steps": []}}]})
                + "</script></head>"
            )
            child = documents["hosted"].replace("</head>", injection, 1)
            parent = (
                '<!doctype html><meta charset="utf-8">'
                '<iframe sandbox="allow-scripts" width="1100" height="800"></iframe>'
                "<script>"
                + ASSET_BRIDGE.replace("DOCUMENT", javascript(child))
                + "</script>"
            )
            route.fulfill(body=parent, content_type="text/html; charset=utf-8")
        elif url.path == "/report.html":
            route.fulfill(
                body=documents["local"], content_type="text/html; charset=utf-8"
            )
        elif url.path == "/asset":
            path = unquote(url.query.removeprefix("path="))
            serve_asset(route, hosted_assets.get(path, path))
        else:
            serve_asset(route, unquote(url.path.removeprefix("/")))

    def check_samples(frame):
        viewer = frame.locator("#view")
        select = frame.locator("#eval-sample")
        expect(select.locator("option")).to_have_count(count)
        for index in range(count):
            if index:
                select.select_option(index=index)
            expect(viewer).to_have_attribute("data-rendered-sample", str(index))
            expect(viewer.locator(":scope > *").first).to_be_visible()
            expect(viewer).not_to_have_attribute("data-render-error", "true")
            stats = viewer.locator(".df-stats")
            if stats.count():
                if re.search(r"\b(NaN|undefined)\b", stats.text_content() or ""):
                    raise ValueError(
                        f"Invalid defect statistics for sample {index + 1}"
                    )
                if not viewer.locator(".df-card").count():
                    raise ValueError(
                        f"Missing defect comparison for sample {index + 1}"
                    )
            if viewer.locator(".conv").count():
                steps = spec["records"][index]["atif"]["steps"]
                for step in steps:
                    if not isinstance(step, dict):
                        continue
                    role = step.get("source") or step.get("role")
                    content = step.get("message", step.get("content"))
                    if (
                        role in ("agent", "assistant")
                        and isinstance(content, str)
                        and content.strip()
                        and not any(
                            text.strip()
                            for text in viewer.locator(
                                ".conv-msg.role-assistant .conv-text"
                            ).all_text_contents()
                        )
                    ):
                        raise ValueError(f"Missing model reply for sample {index + 1}")
                    if (
                        role == "user"
                        and isinstance(content, list)
                        and any(
                            isinstance(part, dict) and part.get("type") in IMAGE_TYPES
                            for part in content
                        )
                        and not viewer.locator(".conv-msg.role-user img").count()
                    ):
                        raise ValueError(
                            f"Missing message image for sample {index + 1}"
                        )
                if viewer.locator(".conv-media-missing").count():
                    raise ValueError(
                        f"Unavailable message media for sample {index + 1}"
                    )
            if not viewer.locator("img").evaluate_all(
                """images => {
                    images.forEach(image => { image.loading = "eager"; });
                    let timeout;
                    const decoded = Promise.all(images.map(image => image.decode()
                        .then(() => true, () => false)))
                        .then(results => results.every(Boolean));
                    const deadline = new Promise(resolve => {
                        timeout = setTimeout(() => resolve(false), 7000);
                    });
                    return Promise.race([decoded, deadline])
                        .finally(() => clearTimeout(timeout));
                }"""
            ):
                raise ValueError(
                    f"A visible image could not be opened for sample {index + 1}"
                )

    with report_browser() as browser:
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.set_default_timeout(7000)
        errors = []
        page.on("pageerror", lambda _: errors.append(True))
        page.route("**/*", serve)
        page.goto(ORIGIN + "/hosted.html")
        expect(page.locator("#view")).to_have_text("等待评测结果")
        page.goto(ORIGIN + "/cloud.html")
        if count:
            check_samples(page.frame_locator("iframe"))
            page.goto(ORIGIN + "/report.html")
            check_samples(page)
        else:
            expect(page.frame_locator("iframe").locator("#view")).to_have_text(
                "等待评测结果"
            )
        if errors:
            raise ValueError("The report raised a browser JavaScript error")
        return {
            "engine": "chromium",
            "browser_version": browser.version,
            "sha256": digests,
            "sample_count": count,
        }


if __name__ == "__main__":
    try:
        print(json.dumps(validate(Path(sys.argv[1]))))
    except ValueError as error:
        print(f"BROWSER_VALIDATION: {error}")
        raise SystemExit(1) from None
    except AssertionError:
        print("BROWSER_VALIDATION: Chromium did not render the expected report content")
        raise SystemExit(1) from None
