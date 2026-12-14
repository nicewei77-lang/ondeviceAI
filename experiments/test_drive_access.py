"""실제 계정이나 Drive 파일을 수정하지 않고 공유 검사를 검증한다."""

from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import json
import os

from experiments import drive_access as access

ME = "owner@example.org"
OTHER = "member@example.org"
MEMBERS = (ME, OTHER)
OWNER = {"type": "user", "role": "owner", "emailAddress": ME}
READER = {"type": "user", "role": "reader", "emailAddress": OTHER.upper()}
OUTPUT = Path("/content/drive/MyDrive/CUB/run")


class DriveAccessTests(TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {access.SECRET: f"{ME}, {OTHER}"})
        env.start()
        self.addCleanup(env.stop)
        self.api = Mock()
        self.api.about().get().execute.return_value = {"user": {"emailAddress": ME}}
        self.files = self.api.files()
        self.files.list().execute.side_effect = [
            {"files": [{"id": name, "mimeType": access.FOLDER}]} for name in ("project", "run")
        ]
        self.meta = {"mimeType": access.FOLDER, "capabilities": {
            "canAddChildren": True, "canListChildren": True}}
        self.files.get().execute.return_value = self.meta
        self.permissions = self.api.permissions().list().execute
        self.permissions.return_value = {"permissions": [OWNER, READER]}

    def test_success_reads_all_pages_without_writes(self):
        self.permissions.side_effect = [{"permissions": [OWNER], "nextPageToken": "more"},
                                        {"permissions": [READER]}]
        access.preflight(OUTPUT, service=self.api)
        self.assertEqual(self.api.permissions().list.call_args.kwargs["pageToken"], "more")
        self.assertEqual(self.api.permissions().list.call_args.kwargs["fileId"], "run")
        self.api.permissions().create.assert_not_called()
        self.api.permissions().update.assert_not_called()
        self.files.create.assert_not_called()

    def test_link_viewer_without_roster_reads_all_pages_only(self):
        self.permissions.side_effect = [{"permissions": [OWNER], "nextPageToken": "more"},
                                        {"permissions": [{"type": "anyone", "role": "reader"}]}]
        with patch.dict(os.environ, {}, clear=True):
            access.preflight_link_viewer(OUTPUT, service=self.api)
        request = self.api.permissions().list.call_args.kwargs
        self.assertEqual(request["pageToken"], "more")
        self.assertEqual(request["fileId"], "run")
        self.assertIn("allowFileDiscovery", request["fields"])
        self.api.about().get().execute.assert_not_called()
        for endpoint in (self.api.permissions(), self.files):
            endpoint.create.assert_not_called()
            endpoint.update.assert_not_called()
            endpoint.delete.assert_not_called()

    def test_link_viewer_valid_non_discoverable_link(self):
        self.permissions.return_value = {"permissions": [
            {"type": "anyone", "role": "reader", "allowFileDiscovery": False}]}
        access.preflight_link_viewer(str(OUTPUT), service=self.api)

    def test_link_viewer_rejects_inactive_or_broader_grants(self):
        viewer = {"type": "anyone", "role": "reader"}
        for grants in ([], [READER], [dict(viewer, role="writer")], [dict(viewer, role="commenter")],
                       [dict(viewer, view="published")], [dict(viewer, deleted=True)],
                       [dict(viewer, expirationTime="2020-01-01T00:00:00Z")],
                       [dict(viewer, allowFileDiscovery=True)], [viewer, dict(viewer, role="writer")]):
            with self.subTest(grants=grants), self.assertRaisesRegex(ValueError, "뷰어"):
                self.files.list().execute.side_effect = [{"files": [{"id": "run", "mimeType": access.FOLDER}]}]
                self.permissions.return_value = {"permissions": grants}
                access.preflight_link_viewer(OUTPUT.parent, service=self.api)

    def test_link_viewer_requires_accessible_folder_and_copy_permission(self):
        self.permissions.return_value = {"permissions": [{"type": "anyone", "role": "reader"}]}
        for changes in (dict(mimeType=access.SHORTCUT), dict(trashed=True), dict(mimeType="text/plain"),
                        dict(capabilities={"canAddChildren": True}), dict(capabilities={"canListChildren": True}),
                        dict(copyRequiresWriterPermission=True)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.files.list().execute.side_effect = [{"files": [{"id": "run", "mimeType": access.FOLDER}]}]
                self.files.get().execute.return_value = {**self.meta, **changes}
                access.preflight_link_viewer(OUTPUT.parent, service=self.api)
        self.permissions.assert_not_called()

    def test_invalid_roster(self):
        for raw in (ME, f"{ME},{ME.upper()}", f"{ME},invalid", f"{ME},"):
            with self.subTest(raw=raw), patch.dict(os.environ, {access.SECRET: raw}):
                with self.assertRaises(ValueError):
                    access.team_emails()

    def test_wrong_signed_in_user(self):
        self.api.about().get().execute.return_value = {"user": {"emailAddress": "outside@example.org"}}
        with self.assertRaisesRegex(ValueError, "명단"):
            access.preflight(OUTPUT, service=self.api)

    def test_private_and_unsupported_grants_fail_without_printing_emails(self):
        for extra in ([], [{"type": "anyone", "role": "reader"}], [dict(READER, type="group")],
                      [dict(READER, view="metadata")], [dict(READER, deleted=True)],
                      [dict(READER, expirationTime="2020-01-01T00:00:00Z")]):
            with self.subTest(extra=extra):
                self.permissions.return_value = {"permissions": [OWNER, *extra]}
                with self.assertRaisesRegex(ValueError, "2번째") as error:
                    access.preflight("run", service=self.api)
                self.assertNotIn(OTHER, str(error.exception))

    def test_no_write_or_trash(self):
        self.meta["capabilities"]["canAddChildren"] = False
        with self.assertRaisesRegex(ValueError, "추가"):
            access.preflight("run", service=self.api)
        self.meta["trashed"] = True
        with self.assertRaisesRegex(ValueError, "휴지통"):
            access.preflight("run", service=self.api)

    def test_missing_or_ambiguous_path(self):
        for matches in ([], [{"id": "1"}, {"id": "2"}], [{"mimeType": access.SHORTCUT}]):
            self.files.list().execute.side_effect = [{"files": matches}]
            with self.assertRaises(ValueError):
                access.preflight(OUTPUT, service=self.api)

    def test_failure_does_not_reveal_api_message(self):
        error = Exception(OTHER)
        error.resp = SimpleNamespace(status=404)
        self.files.get().execute.side_effect = error
        with self.assertRaisesRegex(RuntimeError, "404") as exc:
            access.check_inputs(self.api, {"B70_LAST": "missing"})
        self.assertNotIn(OTHER, str(exc.exception))
        self.assertIn("B70_LAST", str(exc.exception))

    def test_file_download_restrictions(self):
        self.meta.update(mimeType="application/octet-stream", copyRequiresWriterPermission=True)
        with self.assertRaisesRegex(RuntimeError, "다운로드"):
            access.check_inputs(self.api, {"B0": "file"})
        self.meta["capabilities"]["canDownload"] = True
        with self.assertRaisesRegex(ValueError, "2번째"):
            access.check_team(self.api, "file", MEMBERS)
        self.meta["copyRequiresWriterPermission"] = False
        access.check_team(self.api, "file", MEMBERS)

    def test_followup_selects_sources(self):
        path = Path(__file__).parent / "cub_followup/reference/validation.json"
        experiment = SimpleNamespace(output=OUTPUT, ref=json.loads(path.read_text()))
        with patch.object(access, "preflight") as callback:
            access.check_followup(experiment, "prune")
            self.assertEqual(set(callback.call_args.args[1]), {"B0", "B70_LAST"})
            access.check_followup(experiment, "tiny")
            self.assertFalse(callback.call_args.args[1])
            access.check_followup(experiment, "auto")
            self.assertEqual(len(callback.call_args.args[1]), 17)

    def test_drive_links(self):
        for path in ("drive/folders/file_1", "file/d/file_1/view", "open?id=file_1"):
            self.assertEqual(access.drive_id("https://drive.google.com/" + path), "file_1")
        with self.assertRaises(ValueError):
            access.drive_id("https://example.org/drive/folders/file_1")
