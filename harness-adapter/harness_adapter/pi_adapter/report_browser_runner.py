"""Open freshly generated Eval HTML in the project sandbox's Chromium."""

# pyright: reportMissingImports=false

import hashlib
import json
import mimetypes
import os
import sys
import zipfile
from contextlib import contextmanager, nullcontext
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


CHECK_SAMPLE = r"""async (view, {index, reply, images}, redraw = false) => {
    const select = document.querySelector("#eval-sample");
    if (index || redraw) {
        select.selectedIndex = index;
        select.dispatchEvent(new Event("change", {bubbles: true}));
    }
    const rendered = () => view.dataset.renderedSample === String(index);
    const failed = () => view.dataset.renderError === "true";
    if (!rendered() && !failed()) {
        await new Promise(resolve => {
            const done = () => {
                observer.disconnect(); clearTimeout(timer); resolve();
            };
            const observer = new MutationObserver(() => {
                if (rendered() || failed()) done();
            });
            const timer = setTimeout(done, 7000);
            observer.observe(view, {attributes: true});
        });
    }
    if (failed() || !rendered()) return "Report did not render";
    const child = view.firstElementChild;
    const rect = child?.getBoundingClientRect();
    if (!rect?.width || !rect.height ||
        getComputedStyle(child).visibility !== "visible")
        return "Report is not visible";
    const stats = view.querySelector(".df-stats");
    if (stats) {
        if (/\b(NaN|undefined)\b/.test(stats.textContent))
            return "Invalid defect statistics";
        if (!view.querySelector(".df-card")) return "Missing defect comparison";
    }
    if (view.querySelector(".conv")) {
        const replies = view.querySelectorAll(".conv-msg.role-assistant .conv-text");
        if (reply && !Array.from(replies)
            .some(node => node.textContent.trim())) return "Missing model reply";
        if (view.querySelector(".conv-media-missing"))
            return "Unavailable message media";
    }
    const media = Array.from(view.querySelectorAll("img"));
    if (!media.length) return images ? "Missing message image" : null;
    let timeout;
    const deadline = new Promise(resolve => {
        timeout = setTimeout(() => resolve(false), 7000);
    });
    const decoded = Promise.all(media.map(async image => {
        image.loading = "eager";
        if (image.complete === false) {
            await new Promise(resolve => {
                image.addEventListener("load", resolve, {once:true});
                image.addEventListener("error", resolve, {once:true});
            });
        }
        return image.decode().then(() => image.naturalWidth > 0, () => false);
    })).then(results => results.every(Boolean));
    const ok = await Promise.race([decoded, deadline])
        .finally(() => clearTimeout(timeout));
    if (!ok) return "A visible image could not be opened";
    const inputs = view.querySelector(".conv")
        ? view.querySelectorAll(".conv-msg.role-user img") : media;
    const visible = () => Array.from(inputs).filter(image => {
        const rect = image.getBoundingClientRect();
        return rect.width && rect.height &&
            getComputedStyle(image).visibility === "visible";
    });
    if (images > visible().length) {
        // decode() can finish before the onload layout and ResizeObserver.
        await new Promise(resolve => {
            const fallback = setTimeout(resolve, 120);
            requestAnimationFrame(() => requestAnimationFrame(() => {
                clearTimeout(fallback); resolve();
            }));
        });
        if (images > visible().length) return "Missing message image";
    }
    return null;
}"""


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
        if (
            not chromium
            and not environment.get("PLAYWRIGHT_BROWSERS_PATH")
            and not Path(p.chromium.executable_path).is_file()
        ):
            chromium = next(
                (
                    name
                    for name in (
                        "/usr/bin/chromium",
                        "/usr/bin/chromium-browser",
                        "/opt/google/chrome/chrome",
                    )
                    if os.access(name, os.X_OK)
                ),
                None,
            )
        with p.chromium.launch(
            headless=True,
            executable_path=chromium,
            env=environment,
            timeout=15000,
        ) as browser:
            yield browser


# Use the same sequential checks inside the frame, without a Python RPC per
# sample. Only small counters cross the browser boundary.
CHECK_SAMPLES = (
    "async (view, samples) => { const check = "
    + CHECK_SAMPLE
    + """
    const recoverable = new Set([
        "A visible image could not be opened",
        "Missing message image",
        "Unavailable message media",
    ]);
    let retries = 0;
    for (const sample of samples) {
        let error = await check(view, sample);
        for (const delay of [150, 500]) {
            if (!recoverable.has(error)) break;
            // Redraw only this row and repeat every check, including row zero.
            retries++;
            await new Promise(resolve => setTimeout(resolve, delay));
            error = await check(view, sample, true);
        }
        if (error) return {error: error + " for sample " + (sample.index + 1)};
    }
    return {retries};
}"""
)


def validate(directory: Path) -> dict:
    bundle = directory / "browser.pyz"
    documents = {}
    digests = {}
    # The zip app only reads its fixed inputs. Never extract archive paths.
    with zipfile.ZipFile(bundle) if bundle.is_file() else nullcontext() as archive:
        source = zipfile.Path(archive) if archive else directory
        spec = json.loads((source / "input.json").read_bytes())
        for name, checksum in spec["sha256"].items():
            if name not in ("hosted", "local"):
                raise ValueError("Unexpected report document")
            content = (source / f"{name}.html").read_bytes()
            if hashlib.sha256(content).hexdigest() != checksum:
                raise ValueError("HTML changed before sandbox validation")
            documents[name] = content.decode()
            digests[name] = checksum
    count = len(spec["records"])
    standalone = spec.get("standalone", False)
    storage = Path(spec["storage_root"]).resolve() if count and not standalone else None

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

    retries = {}

    def check_samples(frame, kind):
        viewer = frame.locator("#view")
        select = frame.locator("#eval-sample")
        expect(select.locator("option")).to_have_count(count)
        samples = []
        image_count = 0
        for index, record in enumerate(spec["records"]):
            reply = False
            images = 0
            for step in record["atif"]["steps"]:
                if not isinstance(step, dict):
                    continue
                role = step.get("source") or step.get("role")
                content = step.get("message", step.get("content"))
                if (
                    role in ("agent", "assistant")
                    and isinstance(content, str)
                    and content.strip()
                ):
                    reply = True
                if role == "user" and isinstance(content, list):
                    images += sum(
                        isinstance(item, dict) and item.get("type") in IMAGE_TYPES
                        for item in content
                    )
            samples.append({"index": index, "reply": reply, "images": images})
            image_count += images
        result = viewer.evaluate(CHECK_SAMPLES, samples)
        if result.get("error"):
            raise ValueError(f"{result['error']} in {kind}")
        retries[kind] = result["retries"]
        return image_count

    with report_browser() as browser:
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.set_default_timeout(7000)
        errors = []
        page.on("pageerror", lambda _: errors.append(True))
        page.route("**/*", serve)
        page.goto(ORIGIN + "/hosted.html")
        validated_images = {}
        if standalone:
            if not count:
                raise ValueError("An Init preview requires at least one prediction")
            validated_images["hosted"] = check_samples(page, "hosted")
        else:
            expect(page.locator("#view")).to_have_text("等待评测结果")
            page.goto(ORIGIN + "/cloud.html")
            if count:
                validated_images["hosted"] = check_samples(
                    page.frame_locator("iframe"), "hosted"
                )
                page.goto(ORIGIN + "/report.html")
                validated_images["local"] = check_samples(page, "local")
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
            "verified_message_images": validated_images,
            "media_retries": retries,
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
