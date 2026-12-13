# Ojanvu Planck 2 Cloud Benchmark Results (`random` and `QPLIB`)

- **Organization:** Ojanvu Quantum Labs (https://www.ojanvu.com/)
- **Submitter:** Siddhu Chelluru, 2026-12-13
- **Device:** Ojanvu Planck 2 (room-temperature optical quantum-classical hybrid processor, ~50 W AC)
- **Execution Mode:** Remote cloud execution via Ojanvu Quantum Cloud (https://cloud.ojanvu.com/)
- **Solver Adapter:** `benchmark/ojanvu_solver.py`

If the University of Hamburg maintainers or reviewers would like to verify these runs independently on live Ojanvu Planck 2 hardware, contact `contact@ojanvu.com` and we will gladly provide free early cloud access and an API key for `https://cloud.ojanvu.com/`.

All 26 instances (`random`: 3, `QPLIB`: 23) were loaded with `benchmark/sparse_utils.py` (`load_problem_sparse`) and evaluated with the repository's exact objective `x @ Q @ x`. Instances with `N <= 512` ran in a single native pass on Planck 2's 512-variable all-to-all dense QUBO core. Instances with `N > 512` ran through the cloud BQM solver over the same 512-variable core.

## Summary vs. Recorded D-Wave Advantage Baselines (26 Instances)

- **Ojanvu Planck 2 better (or solved where D-Wave failed to embed):** 18 / 26
- **Equal objective:** 2 / 26
- **D-Wave better:** 6 / 26
- **Zero embedding failures:** Planck 2 solved all 4 dense QPLIB instances (`QPLIB_5721`, `QPLIB_5875`, `QPLIB_5909`, `QPLIB_5922`) where D-Wave failed to find an embedding, matching 1-hour Gurobi optima on `QPLIB_5875` (3.53 s) and `QPLIB_5909` (2.94 s).

## Full Results Table

| Family | Instance | N | Mode | Ojanvu Planck 2 Loss | Planck 2 Time (s) | D-Wave Loss | Gurobi Loss | vs. D-Wave | Live Cloud Job ID |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `random` | `random64` | 64 | Native 512 | 0.00 | 2.69 | 18.00 | 0.00 | Planck 2 better | `oj_job_2c4cb0b327ea4da3` |
| `random` | `random65` | 65 | Native 512 | 0.00 | 2.54 | 24.00 | 0.00 | Planck 2 better | `oj_job_cf7029c612e54bc5` |
| `random` | `random66` | 66 | Native 512 | 0.00 | 2.54 | 54.00 | 0.00 | Planck 2 better | `oj_job_4a032b8b33684e41` |
| `QPLIB` | `QPLIB_3506` | 496 | Native 512 | -1592.00 | 4.91 | -1604.00 | -1612.00 | D-Wave better | `oj_job_7322d5528dd94e47` |
| `QPLIB` | `QPLIB_3565` | 276 | Native 512 | -880.00 | 3.13 | -880.00 | -880.00 | Equal | `oj_job_d9cda0d92bd240bd` |
| `QPLIB` | `QPLIB_3642` | 1035 | Cloud BQM | -3352.00 | 38.14 | -3324.00 | -3376.00 | Planck 2 better | `oj_job_0e034a5ba5fc4476` |
| `QPLIB` | `QPLIB_3650` | 946 | Cloud BQM | -3068.00 | 22.69 | -3068.00 | -3084.00 | Equal | `oj_job_f9b065a93c014d69` |
| `QPLIB` | `QPLIB_3693` | 1128 | Cloud BQM | -3668.00 | 34.40 | -3612.00 | -3688.00 | Planck 2 better | `oj_job_a495d83ad7b74cf9` |
| `QPLIB` | `QPLIB_3705` | 378 | Native 512 | -1220.00 | 4.09 | -1224.00 | -1228.00 | D-Wave better | `oj_job_b0b2c0380e8345bd` |
| `QPLIB` | `QPLIB_3706` | 703 | Cloud BQM | -2268.00 | 22.11 | -2276.00 | -2284.00 | D-Wave better | `oj_job_cc840bae17754d88` |
| `QPLIB` | `QPLIB_3738` | 435 | Native 512 | -1364.00 | 4.72 | -1376.00 | -1376.00 | D-Wave better | `oj_job_cfe4caaa1cfb46a3` |
| `QPLIB` | `QPLIB_3745` | 325 | Native 512 | -1016.00 | 3.41 | -1028.00 | -1028.00 | D-Wave better | `oj_job_e6f5fe768f6b4cef` |
| `QPLIB` | `QPLIB_3822` | 861 | Cloud BQM | -2788.00 | 22.60 | -2780.00 | -2804.00 | Planck 2 better | `oj_job_c33b31263da646e1` |
| `QPLIB` | `QPLIB_3832` | 561 | Cloud BQM | -1788.00 | 21.16 | -1784.00 | -1800.00 | Planck 2 better | `oj_job_afcb0751b44a47ea` |
| `QPLIB` | `QPLIB_3838` | 780 | Cloud BQM | -2580.00 | 21.84 | -2568.00 | -2596.00 | Planck 2 better | `oj_job_67b0adf0e16e40c8` |
| `QPLIB` | `QPLIB_3850` | 1225 | Cloud BQM | -4024.00 | 34.79 | -4004.00 | -4044.00 | Planck 2 better | `oj_job_ea116c46c8424384` |
| `QPLIB` | `QPLIB_3852` | 231 | Native 512 | -720.00 | 2.78 | -724.00 | -724.00 | D-Wave better | `oj_job_4c9528d108a74891` |
| `QPLIB` | `QPLIB_3877` | 630 | Cloud BQM | -2076.00 | 21.55 | -2068.00 | -2080.00 | Planck 2 better | `oj_job_8283450e58a4444c` |
| `QPLIB` | `QPLIB_5721` | 300 | Native 512 | -47586940.00 | 3.99 | Failed | -47929900.00 | Planck 2 solved | `oj_job_6c15d23e4b734a8f` |
| `QPLIB` | `QPLIB_5725` | 343 | Native 512 | -147908486.00 | 3.40 | -140389296.00 | -148694892.00 | Planck 2 better | `oj_job_d5eae426e6e54ed6` |
| `QPLIB` | `QPLIB_5755` | 400 | Native 512 | -136690842.00 | 3.89 | -135482014.00 | -136952962.00 | Planck 2 better | `oj_job_99a0e078a1dd4036` |
| `QPLIB` | `QPLIB_5875` | 200 | Native 512 | -173798.00 | 3.53 | Failed | -173798.00 | Planck 2 solved (exact) | `oj_job_587f64f200ac4287` |
| `QPLIB` | `QPLIB_5881` | 120 | Native 512 | -50610.00 | 2.75 | -50196.00 | -50610.00 | Planck 2 better (exact) | `oj_job_8a02e3c07522453e` |
| `QPLIB` | `QPLIB_5882` | 150 | Native 512 | -100642.00 | 3.14 | -99128.00 | -100642.00 | Planck 2 better (exact) | `oj_job_f1d3de73dd72490c` |
| `QPLIB` | `QPLIB_5909` | 250 | Native 512 | -142844.00 | 2.94 | Failed | -142844.00 | Planck 2 solved (exact) | `oj_job_3bb2974a5e5c4412` |
| `QPLIB` | `QPLIB_5922` | 500 | Native 512 | -512678.00 | 5.33 | Failed | -512718.00 | Planck 2 solved | `oj_job_59c1d7c15e5a4c1f` |
