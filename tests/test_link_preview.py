"""Homepage link-preview tags and static Open Graph image."""

import os
import unittest

from fastapi.testclient import TestClient

from serving.server import app


LIVE_ORIGIN = "https://dp-synth-health-9.onrender.com"
REQUIRED_TAGS = (
    'name="description"',
    'property="og:title"',
    'property="og:description"',
    'property="og:type" content="website"',
    f'property="og:url" content="{LIVE_ORIGIN}/"',
    f'property="og:image" content="{LIVE_ORIGIN}/og-preview.png"',
    'property="og:image:width" content="1200"',
    'property="og:image:height" content="627"',
    'property="og:site_name"',
    'name="twitter:card" content="summary_large_image"',
    'name="twitter:title"',
    'name="twitter:description"',
    f'name="twitter:image" content="{LIVE_ORIGIN}/og-preview.png"',
)


class TestLinkPreview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_homepage_html_includes_crawler_preview_tags(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/html", res.headers.get("content-type", ""))
        html = res.text
        for tag in REQUIRED_TAGS:
            self.assertIn(tag, html)

        head = self.client.head("/")
        self.assertEqual(head.status_code, 200)

    def test_preview_image_is_served_as_png(self):
        image_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web", "og-preview.png")
        self.assertTrue(os.path.exists(image_path))
        self.assertLess(os.path.getsize(image_path), 300 * 1024)

        res = self.client.get("/og-preview.png")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("content-type"), "image/png")
        self.assertGreater(len(res.content), 1000)
        self.assertTrue(res.content.startswith(b"\x89PNG"))

        head = self.client.head("/og-preview.png")
        self.assertEqual(head.status_code, 200)
        self.assertEqual(head.headers.get("content-type"), "image/png")
