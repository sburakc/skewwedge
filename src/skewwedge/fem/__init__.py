"""skewwedge.fem — FEM-PML second solver (NGSolve) and far-field extraction; independent of the exact solution.

  wedge_fem          — problem definition (geometrical-optics waves), hand-built polar mesh, radial PML, solve()
  run                — one FEM solution in a separate process (JSON job -> JSON result)
  far_field          — diffraction coefficient from the FEM field (Fresnel / pole models)
  far_field_image    — image poles added to the pole model
  reference          — reference fields from the exact library (comparison only)
NGSolve is an optional dependency (pip install "skewwedge[fem]").
"""
