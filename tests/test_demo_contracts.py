import unittest

from src.demo_data import build_demo_result


class DemoContractTests(unittest.TestCase):
    def test_multi_domain_demo_uses_both_specialists(self):
        result = build_demo_result("multi_domain")

        self.assertTrue(result["demo"])
        self.assertTrue(result["debate_triggered"])
        self.assertIn("task_router", result["agents_used"])
        self.assertIn("risk_analyst", result["agents_used"])
        self.assertIn("cost_analyst", result["agents_used"])
        self.assertIn("deployment_engineer", result["agents_used"])
        self.assertIn("prompt_engineer", result["agents_used"])
        self.assertIn("ml_engineer", result["selected_agents"])
        self.assertIn("infrastructure_analyst", result["selected_agents"])
        self.assertIn("Merged Infrastructure Remediation Plan", result["arbitrated_plan"])
        self.assertIn("Runbook: Shift Checkpoint Sync Window", result["final_plan"])
        self.assertIn("rack_audit.sh", result["final_plan"])
        self.assertIn("NCCL_TIMEOUT", result["final_plan"])
        self.assertEqual(result["deployment_artifacts"], result["final_plan"])

    def test_single_domain_demo_routes_to_one_specialist(self):
        infra = build_demo_result("infra_only")
        ml = build_demo_result("ml_only")

        self.assertIn("infrastructure_analyst", infra["selected_agents"])
        self.assertIn("capacity_planner", infra["selected_agents"])
        self.assertIn("risk_analyst", infra["selected_agents"])
        self.assertIn("cost_analyst", infra["selected_agents"])
        self.assertIn("ml_engineer", ml["selected_agents"])
        self.assertIn("data_scientist", ml["selected_agents"])
        self.assertIn("loop_engineer", ml["selected_agents"])
        self.assertIn("risk_analyst", ml["selected_agents"])
        self.assertIn("cost_analyst", ml["selected_agents"])
        self.assertFalse(infra["debate_triggered"])
        self.assertFalse(ml["debate_triggered"])
        self.assertIn("ML Plan: Model Drift False Positives", ml["arbitrated_plan"])
        self.assertIn("Kolmogorov-Smirnov tests", ml["arbitrated_plan"])
        self.assertIn("alert_suppressor.py", ml["final_plan"])
        self.assertIn("audit_drift_alignment.sql", ml["final_plan"])
        self.assertIn("pre_drift_validator.py", ml["final_plan"])
        self.assertIn("baseline_version.tf", ml["final_plan"])
        self.assertIn("schema_hash", ml["final_plan"])
        self.assertEqual(ml["deployment_artifacts"], ml["final_plan"])


if __name__ == "__main__":
    unittest.main()
