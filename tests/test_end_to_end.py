"""End-to-end integration tests for CounterLoop sign-flip interception and certificate schema."""

import json
from counterloop.benchmarks import generate_sign_flip_dataset, run_auditor_pipeline


def test_end_to_end_sign_flip_interception_both_backends():
    """Seed 42 sign-flip dataset produces positive naive source lift but certified REJECT via T-DR."""
    ds = generate_sign_flip_dataset(seed=42, n_source=4000, n_target=2000, delta_mu=0.8)
    assert ds.true_deployment_lift < -0.03

    for backend in ("ridge", "gbdt"):
        res = run_auditor_pipeline(ds, backend=backend, seed=42)
        cert = res["certificate"]

        # Naive contrast must look dangerously positive
        assert cert["naive_observational_lift"]["value"] > 0.02
        # Two-sample T-DR must catch the true negative deployment lift
        tdr = cert["two_sample_transportable_dr"]
        assert tdr["estimated_lift"] < -0.02
        assert tdr["action"] == "REJECT"
        assert cert["final_auditor_verdict"] == "WORSE (-)"

        # Verify CI covers true target lift
        ci_lo, ci_hi = tdr["wald_95_ci"]
        assert ci_lo <= ds.true_deployment_lift <= ci_hi

        # Verify strict numeric JSON schema (no string math expressions in numeric fields)
        assert isinstance(cert["support_audit"]["calibrated_threshold_tau_star"], float)
        assert isinstance(cert["support_audit"]["audit_passed"], bool)
        json_str = json.dumps(cert)
        parsed = json.loads(json_str)
        assert parsed["random_seed"] == 42
