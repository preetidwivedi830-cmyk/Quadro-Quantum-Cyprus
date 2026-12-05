ANJAY / SM19 — OPENROUTER AI PHYSICS ENGINEER UPGRADE

WHAT THIS ADDS
1. OpenRouter-powered physics gap audit using the actual SM19 equation catalog and callable capabilities.
2. AI selection of missing physical models, equations, solver architecture, implementation steps and validation tests.
3. A deterministic local black-hole formula solver for gravitational radius, Schwarzschild radius, Kerr horizon, equatorial photon orbit, ISCO, horizon angular velocity, gravitational time unit, Eddington luminosity, optional accretion rate, optional Newtonian thin-disk flux and Schwarzschild static redshift.
4. Optional OpenRouter Auto Code generation of an additive Python implementation draft.
5. An SM19 Lab frontend panel for analysis, formula solving and draft generation.

IMPORTANT SCOPE
- The currently installed SM19 already has a Schwarzschild null-geodesic ray tracer, thin-disk emission and Newtonian N-body simulation. These are preserved.
- The new deterministic formulas do not claim to solve GRMHD, full covariant radiation transfer, or relativistic N-body dynamics.
- Model-generated source is syntax-checked and statically screened, saved as a .py draft, and NOT executed automatically. Review and test the generated module before integrating it into the live engine.
- OpenRouter chooses the physics plan and generates proposed additive code. Local vetted functions calculate numeric results. AI-generated formulas not implemented in a vetted calculator are marked as proposals, not executed.

INSTALL ORDER ON GITHUB
1. Create this new file at:
   quadro_quantum_cyprus/quadro_quantum_cyprus/sm19_physics_engineer.py
   Upload the file included in this ZIP at that exact path.
2. Open:
   quadro_quantum_cyprus/quadro_quantum_cyprus/app/main.py
   Apply patches/main_request_model.txt, patches/main_rate_limit.txt, patches/main_route.txt, and patches/main_openrouter_model.txt at the exact anchors described in each file.
3. Open:
   quadro_quantum_cyprus/quadro_quantum_cyprus/sm19.py
   Apply patches/sm19_openrouter_client.txt to AnjayAIClient.__init__.
4. Open:
   quadro_quantum_cyprus/quadro_quantum_cyprus/static/index.html
   Apply patches/index_panel.html and patches/index_controller.js at the exact anchors described.
5. Commit changes to main. Render should redeploy from the existing GitHub connection.

RENDER ENVIRONMENT
The project already checks OPENROUTER_API_KEY in /api/health and uses it in code generation. The new module reuses that key.
Optional settings (defaults shown):
  OPENROUTER_PHYSICS_MODEL=openrouter/auto
  OPENROUTER_CODE_MODEL=openrouter/auto-code
  SM19_OPENROUTER_COST_TIER=high
  OPENROUTER_SITE_URL=https://quadro-quantum-cyprus-3.onrender.com
  OPENROUTER_APP_NAME=Anjay AI - SM19 Physics Engineer

The `openrouter/auto` model is used for model selection and physics architecture; `openrouter/auto-code` is used for implementation generation. Auto Router pricing depends on the model it selects; the cost tier can be changed to low/medium/high/xhigh/max.

TESTS
Run:
  python -m unittest discover -s tests -v

The tests exercise deterministic local formulas only. An actual OpenRouter integration test requires the Render API key and is performed from the deployed website after installation.
