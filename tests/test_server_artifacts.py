import unittest

from server import _extract_artifacts_from_plan, _infer_artifact_owner


class ServerArtifactTests(unittest.TestCase):
    def test_fenced_code_comments_do_not_split_artifacts(self):
        plan = """# Deployment Artifacts

## 1. Runbook
```bash
# comment that is not a markdown heading
echo ok
```

## 2. Rollback
Use the feature flag.
"""

        artifacts = _extract_artifacts_from_plan(plan)

        self.assertEqual([item["title"] for item in artifacts], ["Runbook", "Rollback"])
        self.assertIn("# comment that is not a markdown heading", artifacts[0]["body"])
        self.assertIn("echo ok", artifacts[0]["body"])

    def test_interactive_prompts_in_body_do_not_change_owner(self):
        owner = _infer_artifact_owner(
            "FSDP Async Checkpoint Config Snippet",
            "Python code prevents interactive prompts during ossutil upload.",
        )

        self.assertEqual(owner, "Deployment Engineer")


if __name__ == "__main__":
    unittest.main()
